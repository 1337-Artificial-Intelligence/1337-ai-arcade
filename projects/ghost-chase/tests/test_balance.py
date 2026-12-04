"""M07.1 regressions exercising the simulation at its normal decision cadence."""

from dataclasses import replace

import pytest

from src.config import Config, Difficulty, create_config
from src.environment import (
    Action,
    Apple,
    GhostChaseEnvironment,
    Obstacle,
    SpeedModifier,
    Vector2,
    get_effective_speed,
)
from src.environment.observations import OBSERVATION_VERSION, encode_observation
from src.game_modes.controllers import ScriptedGhostController, ScriptedRunnerController


def step(env):
    return env.step({a: Action.STAY for a in env.active_entity_ids})


@pytest.mark.parametrize("count", (1, 2))
def test_boosted_recovery_and_hysteresis(count):
    env = GhostChaseEnvironment(runner_count=count)
    state = env.reset(31)
    runners = tuple(
        replace(r, position=Vector2(350 - i * 3, 50), penalty=SpeedModifier(0.6, 200))
        for i, r in enumerate(state.runners)
    )
    ghost = replace(
        state.ghost, position=Vector2(349, 600), boost=SpeedModifier(1.35, 200)
    )
    env._state = replace(state, runners=runners, ghost=ghost)
    state, event = step(env)
    assert event.recovery_started and event.runners_overtaken == 1
    assert state.ghost.recovering
    physics = env.config.physics
    speed = get_effective_speed(state.ghost, state.tick, physics)
    assert 0 < speed < get_effective_speed(state.runners[0], state.tick, physics)
    scale = (
        max(physics.runner_base_speed, physics.ghost_base_speed)
        * physics.max_speed_multiplier
    )
    own = encode_observation(env.get_observation("ghost_0"))
    runner_view = encode_observation(env.get_observation("runner_0"))
    assert OBSERVATION_VERSION == 2
    assert own[1] * scale == pytest.approx(speed)
    assert own[2] * scale == pytest.approx(state.ghost.velocity.x)
    assert own[5] == runner_view[9 + 6] == 1
    assert runner_view[9 + 3] * scale == pytest.approx(speed)
    for _ in range(80):
        old_x = state.ghost.x
        state, event = step(env)
        assert not event.recovery_started and event.recovery_tick_fraction == 1
        assert state.ghost.x - old_x == pytest.approx(
            speed / env.config.game.simulation_hz
        )
        lead = max(r.x for r in state.runners) - state.ghost.x
        if lead >= physics.recovery_release_gap:
            assert not state.ghost.recovering
            assert (
                get_effective_speed(state.ghost, state.tick, physics)
                == physics.ghost_base_speed * 1.35
            )
            break
        assert state.ghost.recovering
    else:
        pytest.fail("Recovery never released the brake")


def test_passing_one_runner_continues_pursuit():
    env = GhostChaseEnvironment()
    state = env.reset(7)
    first, second = state.runners
    env._state = replace(
        state,
        runners=(
            replace(first, position=Vector2(350, 50)),
            replace(second, position=Vector2(410, 50)),
        ),
        ghost=replace(
            state.ghost, position=Vector2(349, 600), boost=SpeedModifier(1.35, 20)
        ),
    )
    state, event = step(env)
    assert event.runners_overtaken == 1
    assert not state.ghost.recovering


def test_capture_during_recovery_uses_swept_fraction():
    env = GhostChaseEnvironment(runner_count=1)
    state = env.reset(1)
    env._state = replace(
        state, ghost=replace(state.ghost, position=Vector2(385, 360), recovering=True)
    )
    state, event = step(env)
    assert state.result.captured_runner_ids == ("runner_0",)
    assert 0 < event.capture_fraction < 1
    assert event.recovery_tick_fraction == event.capture_fraction


@pytest.mark.parametrize("difficulty", list(Difficulty))
def test_scripted_runner_executes_changing_route(difficulty):
    config = create_config(difficulty)
    env = GhostChaseEnvironment(config, runner_count=1, include_ghost=False)
    state = env.reset(42)
    controller = ScriptedRunnerController(config)
    apples, moves = 0, set()
    while state.tick < config.game.simulation_hz * 20:
        if state.tick % config.game.ticks_per_decision == 0:
            action = controller.select_action(env.get_observation("runner_0"))
            moves.add(action)
        state, events = env.step({"runner_0": action})
        assert not events.obstacle_collisions
        apples += len(events.collected_apples)
    assert apples and moves == set(Action)


def test_runner_ignores_apple_across_occupied_section():
    env = GhostChaseEnvironment(runner_count=1)
    env.reset(42)
    obs = env.get_observation("runner_0")
    obs = replace(
        obs,
        entity=replace(obs.entity, position=Vector2(401, 150)),
        obstacles=(
            Obstacle(
                entity_id="wall", position=Vector2(400, 200), width=40, height=300
            ),
        ),
        apples=(Apple(entity_id="bait", position=Vector2(425, 550), radius=10),),
        ghost=None,
    )
    controller = ScriptedRunnerController()
    assert controller.select_action(obs) == Action.STAY


def test_ghost_predicts_motion_and_switches_on_physical_evidence():
    env = GhostChaseEnvironment()
    env.reset(1)
    obs = env.get_observation("ghost_0")
    a, b = obs.other_runners
    a = replace(a, position=Vector2(220, 360), velocity=Vector2(250, -300))
    b = replace(b, position=Vector2(700, 520))
    controller = ScriptedGhostController()
    obs = replace(obs, other_runners=(a, b), obstacles=(), apples=())
    assert controller.select_action(obs) == Action.MOVE_UP
    b = replace(b, position=Vector2(111, 390))
    obs = replace(obs, other_runners=(b, a))
    assert controller.select_action(obs) == Action.MOVE_DOWN
    assert (
        controller.select_action(replace(obs, other_runners=(a, b))) == Action.MOVE_DOWN
    )


@pytest.mark.parametrize(
    "change",
    [
        {"section_spacing_min": 140},
        {"stationary_window": 2},
        {"runner_clearance": 60},
        {"generation_attempts": -1},
        {"generation_lookahead": 40},
        {"safe_spawn_distance": 385},
        {"height": 390},
    ],
)
def test_rejects_uncertifiable_generation(change):
    c = Config()
    with pytest.raises(ValueError):
        replace(c, world=replace(c.world, **change))


def test_ghost_cannot_profit_by_delaying_capture_to_farm_apples():
    for difficulty in Difficulty:
        c = create_config(difficulty)
        sections_per_second = (
            c.physics.ghost_base_speed
            * c.physics.max_speed_multiplier
            / c.world.section_spacing_min
        )
        apple_income = (
            sections_per_second
            * c.world.max_apples_per_section
            * c.rewards.ghost_apple_reward
        )
        assert apple_income < -c.game.agent_decision_hz * c.rewards.ghost_time_penalty


@pytest.mark.parametrize("difficulty", list(Difficulty))
@pytest.mark.parametrize("spawn_slot", (-1, 0, 1))
def test_execute_certified_waypoints_at_maximum_speed(difficulty, spawn_slot):
    from src.environment import Runner, WorldGenerator
    from src.environment.physics import (
        advance_entity,
        apple_contact_time,
        obstacle_contact_time,
    )
    from src.game_modes.controllers import action_towards

    config = create_config(difficulty)
    physics, game = config.physics, config.game
    world = replace(config.world, apple_probability=1)
    config = replace(config, world=world)
    generator = WorldGenerator(config, seed=921)
    y = world.height / 2 + spawn_slot * game.runner_spawn_vertical_separation / 2
    runner = Runner(
        entity_id="probe",
        position=Vector2(game.runner_spawn_x, y),
        base_speed=physics.runner_base_speed,
        vertical_speed=physics.runner_vertical_speed,
        radius=physics.runner_radius,
        boost=SpeedModifier(physics.max_speed_multiplier, 1_000_000),
    )
    previous_center = y
    previous_right = runner.x
    tick = 0
    for index in range(64):
        section = generator.generate_section()
        budget = config.travel_budget(section.x - runner.radius - previous_right)
        choices = [
            p.center
            for p in section.passages
            if abs(p.center - previous_center) <= budget
        ]
        # Exercise both extremes when a branch exists.
        target = (max if index % 2 else min)(choices)
        apples = [a for a in section.apples if a.y == target]
        collected = set()
        while runner.left <= section.right:
            if tick % game.ticks_per_decision == 0:
                action = action_towards(
                    runner.y, target, runner.vertical_speed / game.agent_decision_hz / 2
                )
            moved = advance_entity(runner, action, tick, config)
            assert all(
                obstacle_contact_time(runner, moved, o) is None
                for o in section.obstacles
            )
            collected.update(
                a.entity_id
                for a in apples
                if apple_contact_time(runner, moved, a) is not None
            )
            runner = moved
            tick += 1
        assert collected == {a.entity_id for a in apples}
        previous_center = target
        previous_right = section.right + runner.radius


def test_distance_shaping_through_recovery_is_reversible():
    from src.environment.rewards import ghost_distance_reward, runner_distance_reward

    env = GhostChaseEnvironment(runner_count=1)
    state = env.reset(19)
    env._state = start = replace(
        state, ghost=replace(state.ghost, position=Vector2(390, 270), recovering=True)
    )
    end, _ = step(env)
    assert ghost_distance_reward(start, end) > 0
    assert runner_distance_reward(start, end, "runner_0") < 0
    assert ghost_distance_reward(start, end) + ghost_distance_reward(
        end, start
    ) == pytest.approx(0)
