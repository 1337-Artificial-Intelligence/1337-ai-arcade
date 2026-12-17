"""Bidirectional pursuit through the simulation, observation and policy entry points."""

from dataclasses import replace
import math

import numpy as np
import pytest

from src.config import DEFAULT_CONFIG, Difficulty
from src.environment import Action, Apple, GhostChaseEnvironment, Obstacle, SpeedModifier, Vector2
from src.environment.observations import APPLE_OFFSET, OBSERVATION_VERSION, encode_observation
from src.environment.physics import plan_pursuit
from src.environment.rewards import ghost_distance_reward, runner_distance_reward
from src.game_modes.controllers import ScriptedGhostController
from src.training.evaluate_balance import controlled


def scene(ghost_xy, ghost_vx, runner_positions, *, config=DEFAULT_CONFIG):
    env = GhostChaseEnvironment(config, runner_count=len(runner_positions))
    state = env.reset(seed=42)
    env._state = replace(
        state, obstacles=(), apples=(),
        runners=tuple(replace(r, position=Vector2(*xy))
                      for r, xy in zip(state.runners, runner_positions, strict=True)),
        ghost=replace(state.ghost, position=Vector2(*ghost_xy), velocity=Vector2(ghost_vx, 0)),
    )
    return env


def step(env, ghost_action=Action.STAY):
    actions = {r.entity_id: Action.STAY for r in env.state.runners}
    actions[env.state.ghost.entity_id] = ghost_action
    return env.step(actions)


def plan(env):
    state = env.state
    return plan_pursuit(state.ghost, state.runners, state.tick, env.config)


def test_forward_acceleration_to_cruise():
    env = scene((100, 300), 0, [(460, 50)])
    physics = env.config.physics
    for t in range(60):
        old = env.state.ghost
        assert plan(env).mode == "FORWARD"
        state, event = step(env)
        expected = min((t + 1) * physics.ghost_acceleration / 60, old.base_speed)
        assert event.ghost_vx == pytest.approx(expected)
        assert state.ghost.x - old.x == pytest.approx(expected / 60)
        assert state.runners[0].velocity.x == physics.runner_base_speed


def test_velocity_matching_closes_a_purely_vertical_gap():
    env = scene((200, 200), 250, [(200, 410)])
    controller = ScriptedGhostController()
    while not env.is_terminated():
        action = controller.select_action(env.get_observation("ghost_0"))
        assert action == Action.MOVE_DOWN
        assert plan(env).mode == "INTERCEPT"
        state, event = step(env, action)
        assert state.ghost.x == pytest.approx(state.runners[0].x)
        assert event.ghost_vx == 250
    assert state.elapsed_seconds < 0.7
    assert state.result.captured_runner_ids == ("runner_0",)


def test_mixed_sides_use_eta_and_share_vertical_target():
    env = scene((600, 340), 250, [(655, 50), (505, 400)])
    ahead, behind = env.state.runners
    env._state = replace(env.state, runners=(
        replace(ahead, boost=SpeedModifier(1.35, 150)),
        replace(behind, penalty=SpeedModifier(.6, 90)),
    ))
    chosen = plan(env)
    assert chosen.target == env.state.runners[1]
    assert chosen.desired_vx < 0 < chosen.next_vx
    assert chosen.mode == "BRAKING"
    assert ScriptedGhostController().select_action(env.get_observation("ghost_0")) == Action.MOVE_DOWN

    # Swap IDs and order together. The same physical trajectory must win.
    old = env.state
    env._state = replace(old, runners=(replace(old.runners[1], entity_id=ahead.entity_id),
                                       replace(old.runners[0], entity_id=behind.entity_id)))
    swapped = plan(env)
    assert swapped.target.position == chosen.target.position
    assert swapped.next_vx == chosen.next_vx
    assert swapped.aim_y == chosen.aim_y


def test_estimator_accounts_for_penalty_expiration():
    env = scene((300, 260), 259, [(350, 260), (370, 260)])
    a, b = env.state.runners
    long = SpeedModifier(.6, 300)
    env._state = replace(env.state, runners=(replace(a, penalty=long), replace(b, penalty=long)))
    assert plan(env).target_id == a.entity_id
    env._state = replace(env.state, runners=(replace(a, penalty=SpeedModifier(.6, 1)), env.state.runners[1]))
    assert plan(env).target_id == b.entity_id


def test_hysteresis_is_visible_and_releases_for_a_better_interception():
    env = scene((300, 300), 250, [(300, 200), (300, 420)])
    near, far = env.state.runners
    assert plan(env).target_id == near.entity_id
    own = encode_observation(env.get_observation("ghost_0"))
    assert own[6] == 1
    env._state = replace(env.state, ghost=replace(env.state.ghost, target_id=far.entity_id))
    assert plan(env).target_id == far.entity_id
    locked = encode_observation(env.get_observation("ghost_0"))
    assert locked[6] == -1
    assert encode_observation(env.get_observation(near.entity_id))[9 + 7] == -1
    assert encode_observation(env.get_observation(far.entity_id))[9 + 7] == 1
    assert np.array_equal(own[9:102], locked[9:102])
    assert own[-1] < 0 < locked[-1]
    env._state = replace(env.state, runners=(near, replace(far, position=Vector2(300, 690))))
    assert plan(env).target_id == near.entity_id


def test_coincident_candidates_acquire_no_slot_preference():
    env = scene((400, 300), 0, [(200, 350), (200, 350)])
    assert plan(env).target_id is None
    state, _ = step(env)
    assert state.ghost.target_id is None
    assert encode_observation(env.get_observation("ghost_0"))[6] == 0


def test_signed_velocity_and_reverse_apples_in_both_observer_roles():
    env = scene((500, 400), -80, [(240, 100)])
    env._state = replace(env.state, apples=(Apple(entity_id="behind", position=Vector2(446, 400), radius=10),))
    before = env.state.ghost
    chosen = plan(env)
    scale = max(before.base_speed, env.config.physics.runner_base_speed,
                env.config.physics.ghost_reverse_speed) * env.config.physics.max_speed_multiplier
    own = encode_observation(env.get_observation(before.entity_id))
    other = encode_observation(env.get_observation("runner_0"))[9:17]
    assert OBSERVATION_VERSION == 6
    assert own.shape == (151,) and own.dtype == np.float32
    assert own[1] * scale == pytest.approx(chosen.next_vx)
    assert own[2] * scale == pytest.approx(before.velocity.x)
    assert other[3] == own[2] < 0
    assert own[5] == other[6] < 0
    assert own[6] == other[7] == 1
    assert own[8] == pytest.approx(chosen.reverse_room / env.config.world.generation_lookahead)
    assert own[APPLE_OFFSET] == 1 and own[APPLE_OFFSET + 1] < 0
    assert step(env)[0].ghost.velocity.x == pytest.approx(own[1] * scale)


def test_reverse_boost_expiry_brakes_to_unboosted_cruise():
    env = scene((800, 600), -162, [(300, 100)])
    env._state = replace(env.state, ghost=replace(env.state.ghost, boost=SpeedModifier(1.35, 1)))
    first, event = step(env)
    assert first.ghost.velocity.x == pytest.approx(-162)
    assert first.ghost.boost is None
    assert [(e.entity_id, e.modifier) for e in event.expired_modifiers] == [("ghost_0", "boost")]
    for _ in range(5):
        old = env.state.ghost
        state, _ = step(env)
        assert state.ghost.velocity.x == pytest.approx(min(-120, old.velocity.x + 600 / 60))


def test_reverse_sweep_orders_pickups_and_simultaneous_capture():
    # Runners approach from behind on a parallel lane. Only the ghost can
    # contact the two apples on its opposite side.
    contact_dx = math.sqrt(34**2 - 24**2)
    next_vx = -110.0
    runner_x = 400 - contact_dx - (250 - next_vx) / 60 * .6
    env = scene((400, 300), -120, [(runner_x, 276)] * 2)
    pickup_dx = math.sqrt(28**2 - 20**2)
    apples = tuple(Apple(entity_id=name, radius=10,
                         position=Vector2(400 - pickup_dx + next_vx * t / 60, 320))
                   for name, t in (("later", .9), ("earlier", .2), ("tie", .6)))
    wall = Obstacle(entity_id="wall", position=Vector2(390, 295), width=20, height=20)
    env._state = replace(env.state, apples=apples, obstacles=(wall,))
    state, event = step(env)
    assert event.ghost_vx == pytest.approx(next_vx)
    assert event.capture_fraction == pytest.approx(.6)
    assert event.captured_runner_ids == ("runner_0", "runner_1")
    assert state.result.is_draw
    assert [a.object_id for a in event.collected_apples] == ["earlier"]
    assert event.collected_apples[0].fraction == pytest.approx(.2)
    assert not event.obstacle_collisions
    assert {a.entity_id for a in state.apples} == {"later", "tie"}
    assert state.ghost.x == pytest.approx(400 + next_vx / 60 * .6)
    assert all(r.x == pytest.approx(runner_x + 250 / 60 * .6) for r in state.runners)


@pytest.mark.parametrize(("x", "runner_x", "floor"), [(18.3, 25, 18), (502.3, 800, 502)])
def test_world_and_retained_region_stop_negative_momentum(x, runner_x, floor):
    env = scene((x, 100), -120, [(runner_x, 580)])
    state, _ = step(env)
    assert state.ghost.x == pytest.approx(floor)
    old = state.ghost
    state, _ = step(env)
    assert state.ghost.x >= old.x
    assert state.ghost.left >= 0


def test_reverse_collection_and_monotone_cleanup():
    env = scene((760, 600), -120, [(520, 60)])
    apple = Apple(entity_id="reachable", position=Vector2(728, 600), radius=10)
    discarded = replace(apple, entity_id="discarded", position=Vector2(180, 600))
    env._state = replace(env.state, apples=(discarded, apple))
    floor = 0.0
    hits = []
    for t in range(300):
        previous = env.state
        state, event = step(env)
        assert state.ghost.left >= floor - 1e-8
        floor = max(floor, min(state.ghost.left, state.runners[0].left) - env.config.world.cleanup_distance)
        assert discarded not in state.apples
        if t == 0:
            assert apple in state.apples  # The first step is still outside contact.
        for pickup in event.collected_apples:
            if pickup.object_id == apple.entity_id:
                assert state.ghost.x < previous.ghost.x
                hits.append(pickup.entity_id)
        if hits:
            assert apple not in state.apples
    assert hits == ["ghost_0"]
    assert state.ghost.velocity.x > 0
    leading_edge = max(state.ghost.right, state.runners[0].right)
    assert env._generator.next_x > leading_edge + env.config.world.generation_lookahead


def test_reverse_braking_is_deterministic_across_fixed_step_rates():
    def run(hz):
        c = replace(DEFAULT_CONFIG, game=replace(DEFAULT_CONFIG.game, simulation_hz=hz))
        env = scene((850, 600), 180, [(480, 100)], config=c)
        history = [step(env)[0].ghost for _ in range(2 * hz)]
        return history
    reference = run(60)
    assert run(60) == reference
    for hz in (30, 60, 120):
        samples = run(hz)
        assert samples[hz // 2 - 1].velocity.x == pytest.approx(-80.0)
        assert samples[hz - 1].velocity.x < 0 < samples[-1].velocity.x
        assert samples[-1].x == pytest.approx(reference[-1].x, abs=3)


@pytest.mark.parametrize("difficulty", list(Difficulty))
def test_live_and_initialized_overshoots_recover_at_decision_cadence(difficulty):
    shallow, deep, paired = controlled(difficulty, 42)
    assert all(r["captured"] and r["elapsed_seconds"] < 3 for r in (shallow, deep, paired))
    assert shallow["overshoots"] == shallow["recoveries"] == 1
    assert paired["overshoots"] == paired["recoveries"] == 1
    assert deep["backward_seconds"] > .5
    assert paired["direction_changes"] == 2
    assert deep["captures_after_reversing"] == paired["captures_after_reversing"] == 1
    assert 0 < paired["mean_recovery_seconds"] <= paired["elapsed_seconds"]


def test_no_reward_for_closed_motion_loop_with_target_switches():
    env = scene((400, 300), 120, [(370, 220), (430, 380)])
    start = env.state
    states = [replace(start, ghost=replace(start.ghost, position=Vector2(x, y), target_id=target))
              for x, y, target in [(400, 300, None), (425, 325, "runner_1"),
                                   (375, 288, "runner_0"), (400, 300, None)]]
    transitions = list(zip(states, states[1:]))
    assert sum(ghost_distance_reward(a, b) for a, b in transitions) == pytest.approx(0)
    for runner in start.runners:
        assert sum(runner_distance_reward(a, b, runner.entity_id) for a, b in transitions) == pytest.approx(0)


@pytest.mark.parametrize("difficulty", list(Difficulty))
def test_preset_decisions_cannot_clip_distance_shaping(difficulty):
    from src.config import create_config

    config = create_config(difficulty)
    p, r = config.physics, config.rewards
    # Conservative bound on any change of Euclidean separation, even while
    # reversing and steering vertically in opposite directions.
    speed = (p.runner_base_speed + max(p.ghost_base_speed, p.ghost_reverse_speed)) * p.max_speed_multiplier
    delta = math.hypot(speed, p.runner_vertical_speed + p.ghost_vertical_speed) / config.game.agent_decision_hz
    max_reward = delta * max(r.runner_distance_weight, r.ghost_distance_weight) / r.distance_normalization
    assert max_reward < r.distance_reward_clip


@pytest.mark.parametrize("setting", ["ghost_reverse_speed", "ghost_acceleration",
                                     "ghost_braking", "pursuit_response_seconds",
                                     "pursuit_switch_margin_seconds"])
def test_invalid_pursuit_parameters(setting):
    with pytest.raises(ValueError):
        replace(DEFAULT_CONFIG.physics, **{setting: -1})


def test_settled_pursuit_has_no_repeated_overshoot_or_direction_chatter():
    env = scene((450, 610), 250, [(250, 110)])
    speeds, gaps = [], []
    for _ in range(240):
        state, _ = step(env)
        speeds.append(state.ghost.velocity.x)
        gaps.append(state.runners[0].x - state.ghost.x)
    signs = [v > 0 for v in speeds if abs(v) > 1e-7]
    assert sum(a != b for a, b in zip(signs, signs[1:])) == 2
    assert max(abs(gap) for gap in gaps[-30:]) < 0.1
    assert max(abs(v - 250) for v in speeds[-30:]) < 0.5


def test_scripted_aim_accounts_for_targets_imminent_passage():
    env = scene((100, 250), 259, [(300, 250)])
    block = Obstacle(entity_id="top", position=Vector2(345, 0), width=30, height=330)
    env._state = replace(env.state, obstacles=(block,))
    assert plan(env).target_id == "runner_0"
    action = ScriptedGhostController().select_action(env.get_observation("ghost_0"))
    assert action == Action.MOVE_DOWN


def test_faster_runner_can_reach_a_still_forward_moving_ghost_from_behind():
    env = scene((400, 300), 100, [(365, 300)])
    state, event = step(env)
    assert 0 < event.ghost_vx < 250
    assert 0 < event.capture_fraction < 1
    assert state.ghost.x - state.runners[0].x == pytest.approx(34)


def test_ghost_can_stop_at_world_origin_before_resuming():
    env = scene((18, 300), -120, [(210, 100)])
    state, event = step(env)
    assert event.ghost_vx == 0 and state.ghost.left == 0
    assert step(env)[1].ghost_vx > 0


def test_live_geometry_stays_with_participants_over_a_full_timeout():
    env = scene((450, 620), 250, [(250, 60)])
    world = env.config.world
    max_live = 0
    while not env.is_terminated():
        state, _ = step(env)
        edges = (state.ghost, *state.runners)
        spread = max(e.right for e in edges) - min(e.left for e in edges)
        live_sections = len({o.x for o in state.obstacles})
        length = spread + world.cleanup_distance + world.generation_lookahead + world.obstacle_width_max
        assert live_sections <= 1 + math.ceil(length / world.section_spacing_min)
        max_live = max(max_live, live_sections)
    assert env._generator.generated_sections > 2 * max_live
