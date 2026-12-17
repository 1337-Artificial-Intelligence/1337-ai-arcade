"""Finite gate, chronology, schema migration and presentation regressions."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.agents.dqn import DQNAgent, FrozenPolicy, migrate_v4
from src.environment import Action, GhostChaseEnvironment, SpeedModifier, Vector2
from src.environment.escape import prepare_exit, entry_fraction
from src.environment.multi_agent_wrapper import GhostChaseParallelEnv, GhostChaseSingleAgentEnv
from src.environment.observations import ESCAPE_OFFSET, OBSERVATION_SIZE, encode_observation
from src.game_modes.controllers import ScriptedRunnerController
from src.game_modes.human_playing import MatchSession, GameMode, run_game
from src.training.experiment import load, resolve
from src.training.pipeline import parser, experiment
from src.training.policies import snapshot


@pytest.fixture
def config():
    return load("configs/club-fair.toml").config


def actions(env, move=Action.STAY):
    return {k: move for k in env.active_entity_ids}


def staged(env, placements, tick_offset=-1):
    """Place runners relative to the real generated gate. Keep the ghost behind."""
    s = env.state
    d = prepare_exit(env.config, s)
    rs = tuple(replace(r, position=Vector2(d.x+dx, d.y+dy))
               for r, (dx, dy) in zip(s.runners, placements, strict=True))
    env._state = replace(s, runners=rs, door=d, tick=d.unlock_tick+tick_offset)
    return d


@pytest.mark.parametrize("duration", [60, 120, 180])
def test_full_seeded_escape(duration, config):
    c = replace(config, game=replace(config.game, match_duration_seconds=duration))
    env = GhostChaseEnvironment(c, runner_count=1, include_ghost=False)
    s = env.reset(seed=1729)
    ctrl = ScriptedRunnerController(c)
    boundary = c.game.match_duration_ticks
    generated = door_x = None
    while not s.is_finished:
        if s.tick % c.game.ticks_per_decision == 0:
            move = ctrl.select_action(env.get_observation("runner_0"))
        before = s
        s, events = env.step(actions(env, move))
        if s.door:
            if generated is None:
                assert s.tick == boundary - c.game.seconds_to_ticks(c.escape.preview_seconds)
                generated, door_x = env._generator.generated_sections, s.door.x
                assert set(s.obstacles) <= set(before.obstacles)
                assert all(o.right + c.escape.approach_length <= door_x for o in s.obstacles)
            assert env._generator.generated_sections == generated and s.door.x == door_x
            assert s.door.unlocked(s.tick) == (s.tick >= boundary)
            assert s.runners[0].x <= door_x
            if s.tick < boundary:
                assert not events.escapes
    assert env._generator.generate_until(1e12) == ()
    assert s.reason_for("runner_0") == "escaped"
    assert boundary <= s.runners[0].escaped_at <= s.door.deadline_tick
    assert s.runners[0].x == door_x


@pytest.mark.parametrize("dy", [-340, 0, 340])
def test_locked_wall_boost_and_alignment(config, dy):
    env = GhostChaseEnvironment(config, runner_count=1, include_ghost=False)
    env.reset(seed=5)
    door = staged(env, [(-1, dy)], -2)
    r = env.state.runners[0]
    env._state = replace(env.state, runners=(replace(r, boost=SpeedModifier(
        multiplier=config.physics.max_speed_multiplier, expires_at_tick=door.unlock_tick+20)),))
    s, events = env.step(actions(env))
    assert s.runners[0].x == door.x and s.runners[0].velocity.x == 0 and not events.escapes
    s, events = env.step(actions(env))
    if dy:
        assert not s.is_finished
        while not s.is_finished:
            s, events = env.step(actions(env, Action.MOVE_DOWN if dy < 0 else Action.MOVE_UP))
    assert events.escapes and s.result.reason.value == "escaped"
    if not dy:
        assert events.escapes[0].fraction == 1.0 and r.entity_id in s.result.escaped_runner_ids


def test_trailer_window_certified_and_bounded(config):
    env = GhostChaseEnvironment(config, include_ghost=False)
    s = env.reset(seed=2)
    env._state = replace(s, runners=(replace(s.runners[0], position=Vector2(11000,360)),s.runners[1]))
    door = staged(env, [(0, 0), (-10000, -340)])
    leading, trailing = env.state.runners
    env._state = replace(env.state, runners=(leading, replace(trailing, penalty=SpeedModifier(
        multiplier=config.physics.obstacle_speed_multiplier, expires_at_tick=door.unlock_tick+10000))))
    s, events = env.step(actions(env))
    assert events.escapes and not s.is_finished and env.active_entity_ids == ("runner_1",)
    grace = (s.door.deadline_tick - door.unlock_tick)/s.simulation_hz
    assert 8 < grace < 70
    retired = s.runners[0]
    ctrl = ScriptedRunnerController(config)
    while not s.is_finished:
        s, _ = env.step(actions(env, ctrl.select_action(env.get_observation("runner_1"))))
    assert s.result.escaped_runner_ids == ("runner_0", "runner_1")
    assert retired == s.runners[0] and s.tick <= s.door.deadline_tick


@pytest.mark.parametrize("fraction,outcome", [(0.25,"capture"), (.5,"capture"), (.75,"escaped")])
def test_continuous_order_and_contact_position(config, monkeypatch, fraction, outcome):
    import src.environment.environment as sim
    env = GhostChaseEnvironment(config, runner_count=1)
    env.reset(seed=5)
    d = staged(env, [(-2,0)], 1)
    r = env.state.runners[0]
    g = env.state.ghost
    gap = g.capture_radius + r.radius + 4*fraction
    env._state = replace(env.state, ghost=replace(g, position=Vector2(r.x-gap,r.y)))
    def move(entity, *_):
        dx = 8 if entity.entity_id == "ghost_0" else 4
        return replace(entity, position=Vector2(entity.x+dx,entity.y))
    monkeypatch.setattr(sim,"advance_entity",move)
    s, events = env.step(actions(env))
    assert s.reason_for("runner_0") == outcome
    assert s.runners[0].x == pytest.approx(r.x+4*min(.5,fraction))
    assert (events.capture_fraction if outcome=="capture" else events.escapes[0].fraction) == pytest.approx(min(.5,fraction))


@pytest.mark.parametrize("slot",[0,1])
def test_individual_parallel_termination_and_reward(config, slot):
    wrapper = GhostChaseParallelEnv(config)
    wrapper.reset(seed=8)
    env = wrapper.simulation
    places = [(0,0),(-800,250)]
    if slot:
        places.reverse()
    door = staged(env, places)
    obs,rewards,done,trunc,infos = wrapper.step(actions(env))
    winner,other = f"runner_{slot}", f"runner_{1-slot}"
    assert done == {winner:True,other:False,"ghost_0":False} and not any(trunc.values())
    assert infos[winner]["termination_reason"]=="escaped"
    assert infos[winner]["reward_breakdown"]["terminal"]==config.rewards.runner_escape_reward
    assert infos[other]["reward_breakdown"]["terminal"]==0
    assert env.pursuit.target_id == other and winner not in wrapper.agents
    assert obs[other][ESCAPE_OFFSET+9] == 1 and obs["ghost_0"][ESCAPE_OFFSET+9] == 1
    env._state = replace(env.state,tick=env.state.door.deadline_tick-1)
    _,rewards,done,trunc,infos=wrapper.step(actions(env))
    assert winner not in rewards and all(done.values()) and not any(trunc.values())
    assert infos[other]["reward_breakdown"]["terminal"]==config.rewards.runner_escape_failure_penalty
    assert infos["ghost_0"]["ghost_succeeded"] is False
    assert infos["ghost_0"]["reward_breakdown"]["terminal"]==config.rewards.ghost_escape_failure_penalty
    assert env.state.result.outcome_for_runner(winner).value=="win" and env.state.reason_for(other)=="escape_expired"


@pytest.mark.parametrize("contact",["enter","capture","double_capture","double_escape","mixed"])
def test_final_tick_inclusive(config, contact):
    env=GhostChaseEnvironment(config)
    env.reset(seed=3)
    d=staged(env,[(-config.physics.runner_base_speed/config.game.simulation_hz,0),(0,200)])
    s=env.state
    first,second=s.runners
    ghost=s.ghost
    if contact in ("capture","double_capture"):
        # Vertical swept tangent at the last instant while stationary against the gate.
        first=replace(first,position=Vector2(d.x, d.y))
        ghost=replace(ghost,position=Vector2(d.x,d.y-ghost.capture_radius-first.radius-ghost.vertical_speed/config.game.simulation_hz))
        if contact=="double_capture":
            second=replace(second,position=first.position)
        # Position the contact outside the aperture so neither runner escapes at t=0.
        offset=150
        first=replace(first,position=Vector2(d.x,first.y+offset))
        if contact == "double_capture":
            second=replace(second,position=first.position)
        ghost=replace(ghost,position=Vector2(d.x,ghost.y+offset),velocity=Vector2())
    elif contact=="double_escape":
        second=replace(second,position=first.position)
    elif contact=="mixed":
        # One runner enters at the start of the tick, the other is captured then.
        first=replace(first,position=Vector2(d.x,d.y))
        ghost=replace(ghost,position=second.position)
    env._state=replace(s,ghost=ghost,runners=(first,second),tick=d.deadline_tick-1)
    move=actions(env); move["ghost_0"]=Action.MOVE_DOWN
    s,e=env.step(move)
    if contact=="enter":
        assert e.escapes[0].fraction==pytest.approx(1) and s.reason_for("runner_0")=="escaped"
        assert s.reason_for("runner_1")=="escape_expired"
    elif contact.endswith("capture"):
        assert e.capture_fraction==pytest.approx(1)
        assert s.result.is_draw==(contact=="double_capture")
    elif contact=="mixed":
        assert s.result.captured_runner_ids==("runner_1",) and s.result.escaped_runner_ids==("runner_0",)
    else:
        assert s.result.reason.value=="escaped" and len(e.escapes)==2


def test_absolute_time_and_gate_features(config):
    views=[]
    for duration in (60,180):
        cfg=replace(config,game=replace(config.game,match_duration_seconds=duration))
        env=GhostChaseEnvironment(cfg)
        env.reset(seed=6)
        env._state=replace(env.state,tick=cfg.game.match_duration_ticks//2)
        x=encode_observation(env.get_observation("runner_0"),cfg)
        assert x.shape==(OBSERVATION_SIZE,) and x[7]==.5
        views.append(x)
    assert views[0][ESCAPE_OFFSET+1] < views[1][ESCAPE_OFFSET+1]
    d=staged(env,[(0,-200),(-100,0)],0)
    tail=encode_observation(env.get_observation("runner_0"),cfg)[ESCAPE_OFFSET:102]
    assert tail[3]==tail[7]==tail[-1]==1 and tail[4]==0 and tail[5]>0 and tail[8]>0


@pytest.mark.parametrize("role",["runner","ghost"])
@pytest.mark.parametrize("device",["cpu","cuda"])
def test_original_v4_weight_transfer(config,role,device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p=Path("tests/fixtures/release-survival-m15")/f"{role}.pt"
    data=torch.load(p,weights_only=True,map_location="cpu")
    manifest=json.loads((p.parent/"manifest.json").read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest["policies"][role]["sha256"]
    old=FrozenPolicy.from_state(data,role=role,observation_version=4,observation_size=ESCAPE_OFFSET,device=device)
    migrated=snapshot(p,role)
    first=migrated["online"]["network.0.weight"]
    assert torch.equal(first[:,:ESCAPE_OFFSET],data["online"]["network.0.weight"])
    assert not first[:,ESCAPE_OFFSET:].count_nonzero()
    current=FrozenPolicy.from_state(migrated,role=role,device=device)
    x=np.random.default_rng(18).uniform(-1,1,(32,OBSERVATION_SIZE)).astype("f")
    a,b=old.q_values(x[:,:ESCAPE_OFFSET]),current.q_values(x)
    # CUDA selects a different GEMM tile for the wider zero-padded matrix.
    np.testing.assert_allclose(a,b,rtol=5e-6,atol=2e-5 if device=="cuda" else 1e-5)
    np.testing.assert_array_equal(a.argmax(1),b.argmax(1))
    agent=DQNAgent(role=role,device=device,config=config)
    agent.restore(data,resume=False)
    assert len(agent.replay)==0 and not agent.optimizer.state and agent.decisions==0
    assert all(torch.equal(a,b) for a,b in zip(agent.online.parameters(),agent.target.parameters(),strict=True))
    with pytest.raises(ValueError,match="observation"):
        agent.restore(data,resume=True)
    with pytest.raises(ValueError):
        FrozenPolicy.from_state(dict(data,observation_version=99),role=role)
    with pytest.raises(ValueError):
        migrate_v4(dict(data,observation_size=90),role)


@pytest.mark.parametrize("key,value", [
    ("escape.preview_seconds",61), ("escape.grace_seconds",0), ("escape.door_height",20),
    ("escape.door_height",800), ("escape.approach_length",1), ("environment.available_durations",[]),
    ("training.durations",[]), ("training.duration_weights",[.1,.2,.3]), ("training.duration_weights",[-1,1,1]),
    ("training.durations",[60,60,120]), ("effects.warning_distance",0)])
def test_invalid_settings(key,value):
    with pytest.raises(ValueError):
        load("configs/club-fair.toml",[(key,value)])


def test_cli_precedence_and_release_config():
    exp=experiment(parser().parse_args(["--phase","runner","--duration","60","--set","environment.match_duration_seconds=120"]))
    assert exp.config.game.match_duration_seconds==60 and not exp.training.sample_durations
    assert exp.config.difficulty.value=="hard" and resolve(exp.resolved())==exp


def test_real_menu_duration_and_abort(tmp_path,monkeypatch):
    import pygame
    monkeypatch.setenv("SDL_VIDEODRIVER","dummy");monkeypatch.setenv("SDL_AUDIODRIVER","dummy")
    keys=iter([pygame.K_TAB,pygame.K_RETURN,pygame.K_ESCAPE,pygame.K_q])
    monkeypatch.setattr(pygame.event,"get",lambda:[pygame.event.Event(pygame.KEYDOWN,key=next(keys))])
    path=tmp_path/"play.jsonl"
    assert run_game(profile="configs/club-fair.toml",scripted=True,playtest_log=path)==0
    row=json.loads(path.read_text())
    assert row["limit"]==60 and row["difficulty"]=="hard" and row["reason"]=="aborted"


def test_human_vs_spectator_individual_escape_and_restart(config):
    for mode,done in [(GameMode.COMPETITIVE,True),(GameMode.SPECTATOR,False)]:
        session=MatchSession(config,mode,seed=8)
        staged(session.environment,[(0,0),(-300,250)])
        session.step(Action.STAY)
        assert session.is_finished==done and not session.state.is_finished
        if not done:
            session.step(Action.STAY)
        session.reset()
        assert not session.is_finished and session.state.tick==0 and not session.state.door
        assert session.stats["runner_0"]["apples"]==0 and not session.state.runners[0].escaped


def test_official_escape_apis(config):
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import parallel_api_test
    parallel_api_test(GhostChaseParallelEnv(config),num_cycles=64)
    check_env(GhostChaseSingleAgentEnv(config,learner_id="runner_0"),skip_render_check=True)


def test_locked_open_portal_effects_pause_and_animation(config, monkeypatch):
    import pygame
    from src.graphics_engine import GraphicsEngine
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    session = MatchSession(config, GameMode.COMPETITIVE, seed=4)
    door = staged(session.environment, [(0, 0), (-400, 260)])
    with GraphicsEngine(config) as gfx:
        gfx.reset_camera(session.state, "runner_0")
        gfx.draw_match(session.state, "runner_0")
        locked = pygame.image.tostring(gfx.canvas, "RGB")
        frozen = session.state
        gfx.draw_match(frozen, "runner_0", paused=True)
        assert session.state is frozen and not door.unlocked(frozen.tick)
        s, events = session.step(Action.STAY)
        gfx.feedback(s, events, "runner_0")
        gfx.draw_match(s, "runner_0", dt=.1)
        assert pygame.image.tostring(gfx.canvas, "RGB") != locked and gfx.bursts
        gfx.draw_match(s, "runner_0", dt=.5)
        assert not gfx.bursts and session.state is s
        gfx.reset_effects()
        assert gfx.opened_at is None and gfx.shake_until == 0
        assert gfx.config.effects.proximity_warning
        gfx.config = replace(config, effects=replace(config.effects, proximity_warning=False,
            speed_trails=False, particles=False, sound=False, screen_shake=False, final_countdown=False))
        gfx.draw_match(s, "runner_0")


def test_gate_practice_reset_and_external_truncation(config):
    env = GhostChaseParallelEnv(config, max_decisions=1)
    def episode():
        obs, _ = env.reset(seed=15, options={"gate_practice":True})
        s = env.simulation.state
        assert s.door and s.tick < s.door.unlock_tick
        assert all(0 < s.door.x-r.x < config.escape.approach_length for r in s.runners)
        _, _, done, cut, _ = env.step(actions(env.simulation))
        assert all(cut.values()) and not any(done.values())
        return obs
    a,b = episode(),episode()
    for key in a:
        np.testing.assert_array_equal(a[key],b[key])


def test_fixed_window_requires_certified_bound(config):
    with pytest.raises(ValueError,match="reachability"):
        replace(config,escape=replace(config.escape,window_policy="fixed"))
    c=replace(config,escape=replace(config.escape,grace_seconds=900.0,window_policy="fixed"))
    env=GhostChaseEnvironment(c)
    env.reset(seed=10,gate_practice=True)
    while env.state.tick < env.state.door.unlock_tick:
        env.step(actions(env))
    assert env.state.door.deadline_tick-env.state.door.unlock_tick == c.game.seconds_to_ticks(900)
    for setting in ("require_door_entry", "stop_generation_at_exit"):
        with pytest.raises(ValueError):
            load("configs/club-fair.toml", [(f"escape.{setting}", False)])


def test_frontier_and_reverse_cleanup_reproduce(config):
    def run():
        env = GhostChaseEnvironment(config)
        state = env.reset(seed=712)
        # The projecting ghost is ahead of both runners and must brake and reverse.
        ghost = replace(state.ghost, position=Vector2(2200, 65), velocity=Vector2(-50, 0))
        tick = config.game.match_duration_ticks - config.game.seconds_to_ticks(config.escape.preview_seconds) - 1
        env._state = replace(state, ghost=ghost, tick=tick)
        s, _ = env.step(actions(env))
        retained = {o.entity_id for o in s.obstacles}
        assert retained == {o.entity_id for o in state.obstacles} and env._generator.finished
        generated = env._generator.generated_sections
        removed_right = 0
        for _ in range(120):
            prev = s
            s, _ = env.step(actions(env))
            disappeared = set(prev.obstacles)-set(s.obstacles)
            removed_right = max([removed_right, *(o.right for o in disappeared)])
            assert s.ghost.left >= removed_right
            assert env._generator.generated_sections == generated
            if s.is_finished:
                break
        return s
    assert run() == run()


def test_gate_steering_and_timed_feedback(config, monkeypatch):
    from src.environment import ContactEvent, StepEvents
    from src.graphics_engine import GraphicsEngine
    monkeypatch.setenv("SDL_VIDEODRIVER","dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER","dummy")
    session = MatchSession(config, GameMode.COMPETITIVE, seed=1)
    e = ContactEvent("runner_0","obstacle",.5)
    events = StepEvents(tick=1,obstacle_collisions=(e,),collected_apples=(e,))
    with GraphicsEngine(config) as gfx:
        gfx.feedback(session.state,events,"runner_0")
        assert len(gfx.bursts)==2 and gfx.shake_until>0
        gfx.reset_effects()
        gfx.config = replace(config,effects=replace(config.effects,particles=False,screen_shake=False,sound=False))
        gfx.feedback(session.state,events,"runner_0")
        assert not gfx.bursts and gfx.shake_until==0


def test_exit_potential_and_natural_termination_override_truncation(config):
    config = replace(config,rewards=replace(config.rewards,exit_progress_weight=2.0))
    env = GhostChaseSingleAgentEnv(config, learner_id="runner_0", runner_count=2,
                                  opponents={"runner_1": ScriptedRunnerController(config)}, max_decisions=1)
    env.reset(seed=0)
    door = staged(env.simulation,[(-1,0),(-50,-250)],1)
    _, _, done, cut, info = env.step(Action.STAY)
    assert done and not cut and info["termination_reason"]=="escaped"
    assert info["reward_breakdown"]["terminal"]==config.rewards.runner_escape_reward
    assert env.simulation.state.runners[0].escaped_at < door.unlock_tick+2


def test_survivors_hold_actions_until_the_next_decision(config):
    env = GhostChaseParallelEnv(config)
    env.reset(seed=2)
    door = staged(env.simulation, [(-1,0),(-400,180)], 0)
    _, _, done, _, info = env.step(actions(env.simulation))
    assert done["runner_0"] and not done["runner_1"]
    assert info["runner_0"]["tick"] == door.unlock_tick + 1
    assert info["runner_1"]["tick"] == door.unlock_tick + config.game.ticks_per_decision
    assert info["runner_0"]["elapsed_seconds"] < info["runner_1"]["elapsed_seconds"]


def test_capture_before_unlock_keeps_terminal_clock_and_door_locked(config):
    env = GhostChaseEnvironment(config, runner_count=1)
    state = env.reset(seed=4)
    env._state = replace(state, tick=config.game.match_duration_ticks-1,
                         runners=(replace(state.runners[0],position=state.ghost.position),))
    state, _ = env.step(actions(env))
    assert state.result.contact_fraction == 0
    assert state.remaining_seconds(config.game.match_duration_ticks) == pytest.approx(config.game.delta_time)
    assert not state.door.unlocked(state.instant_tick)
    assert encode_observation(env.get_observation("runner_0"),config)[ESCAPE_OFFSET+7] == 0


def test_preview_spanning_the_whole_match_starts_at_reset(config):
    cfg = replace(config, game=replace(config.game, match_duration_seconds=10))
    env = GhostChaseEnvironment(cfg)
    state = env.reset(seed=6)
    assert state.door and env._generator.finished and not state.door.unlocked(state.instant_tick)
