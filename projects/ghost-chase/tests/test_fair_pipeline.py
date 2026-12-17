"""Release-contract regressions using the real simulator, trainers and exported models."""

import json
import random
import zipfile
from dataclasses import replace

import pytest
import torch

from src.agents import DQNAgent, FrozenPolicy
from src.config import create_config
from src.environment import Action, GhostChaseEnvironment, Vector2
from src.environment import observations
from src.game_modes.human_playing import GameMode, MatchSession, run_game
from src.training.experiment import load, resolve
from src.training.fair_trainer import (
    Block,
    PhaseTrainer,
    add_history,
    choose_opponent,
    initialize_agent,
)
from src.training.match_evaluation import panel
from src.training.pipeline import execute, experiment, parser
from src.training.policies import digest, snapshot
from src.training.release import verify_files
from src.training.release_checks import verify_outcomes


def parsed(*args):
    return parser().parse_args(list(map(str, args)))


def tiny(**settings):
    return load(
        "tests/fixtures/short-match.toml",
        [
            ("training.tensorboard", False),
            *((f"training.{k}", v) for k, v in settings.items()),
        ],
    )


@pytest.fixture
def runner(tmp_path):
    path = tmp_path / "initial.pt"
    DQNAgent(role="runner", device="cpu", settings=tiny().runner).save_checkpoint(
        path, include_replay=False
    )
    return path


def test_event_defaults_and_cli_precedence(tmp_path):
    profile = tmp_path / "profile.toml"
    profile.write_text("[training]\nseed=7\n[runner]\ngamma=0.97\n")
    exp = experiment(
        parsed(
            "--config",
            profile,
            "--phase",
            "runner",
            "--seed",
            9,
            "--set",
            "runner.gamma=0.98",
        )
    )
    assert (
        exp.config.game.match_duration_ticks == 10800
        and exp.config.game.ticks_per_decision == 4
    )
    assert exp.config.physics == create_config("hard").physics
    assert exp.config.world == create_config("hard").world
    assert (
        exp.training.seed == 9 and exp.runner.gamma == 0.98 and exp.ghost.gamma == 0.99
    )
    assert resolve(exp.resolved()) == exp
    path = tmp_path / "config.json"
    path.write_text(json.dumps(exp.resolved()))
    assert (
        load(path, [("environment.difficulty", "easy")]).config.physics
        == create_config("easy").physics
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("x.seed", 42),
        ("runner.gama", 0.9),
        ("runner.batch_size", True),
        ("ghost.gamma", 1.9),
        ("training.threads", -1),
        ("training.replay", "unknown"),
        ("training.seed", -1),
        ("training.scripted_probability", 0.9),
        ("training.pursuit_strengths", [0]),
        ("training.ghost_stages", ["G5"]),
        ("world.min_passages", 3.5),
        ("environment.simulation_hz", 59),
        ("training.ghost_curriculum", "false"),
        ("environment.match_duration_seconds", float("nan")),
        ("training.runner_opponents", [1]),
    ],
)
def test_reject_invalid_settings(key, value):
    with pytest.raises(ValueError):
        resolve({}, [(key, value)])


def test_full_180_second_match_and_competitive_results():
    config = load("configs/survival-only.toml").config
    env = GhostChaseEnvironment(config)
    state = env.reset(seed=10)
    # Keep the two runners at opposite walls, with the ghost steering level.
    order = sorted(state.runners, key=lambda r: r.y)
    actions = {
        order[0].entity_id: Action.MOVE_UP,
        order[1].entity_id: Action.MOVE_DOWN,
        "ghost_0": Action.STAY,
    }
    while not state.is_finished:
        state, _ = env.step(actions)
    assert state.tick == 10800 and state.result.reason.value == "timeout"
    assert [
        state.result.outcome_for_runner(r.entity_id).value for r in state.runners
    ] == ["win", "win"]
    assert verify_outcomes(config) == dict(
        timeout="win",
        human_first="loss",
        ai_first="win",
        simultaneous="draw",
        exit="aborted",
    )


@pytest.mark.parametrize(
    "fraction,reason", [(0.99, "capture"), (1.0, "capture"), (1.01, "timeout")]
)
def test_swept_capture_at_deadline(fraction, reason):
    config = load("configs/survival-only.toml").config
    env = GhostChaseEnvironment(config)
    state = env.reset(seed=10)
    ghost = replace(
        state.ghost,
        position=Vector2(300, 300),
        velocity=Vector2(config.physics.runner_base_speed, 0),
    )
    gap = (
        ghost.capture_radius
        + state.runners[0].radius
        + fraction * ghost.vertical_speed / config.game.simulation_hz
    )
    first = replace(state.runners[0], position=Vector2(300, 300 + gap))
    second = replace(state.runners[1], position=Vector2(600, 100))
    env._state = replace(
        state,
        tick=config.game.match_duration_ticks - 1,
        runners=(first, second),
        ghost=ghost,
    )
    state, events = env.step(
        {"runner_0": Action.STAY, "runner_1": Action.STAY, "ghost_0": Action.MOVE_DOWN}
    )
    assert state.result.reason.value == reason
    if reason == "capture":
        assert events.capture_fraction == pytest.approx(fraction)
        assert state.result.outcome_for_runner("runner_0").value == "loss"


def test_finetune_sync_architecture_replay_optimizer(runner):
    exp = tiny()
    policy = snapshot(runner, "runner")
    b = Block("runner", "hard", 1, 12)
    distribution = {"phase": "runner"}
    agent = initialize_agent(exp, b, 4, policy, None, distribution)
    assert len(agent.replay) == 0 and agent.epsilon == exp.runner.epsilon_start
    assert digest(agent.checkpoint_state(include_replay=False)) == policy["identity"]
    assert all(
        torch.equal(x, y)
        for x, y in zip(
            agent.online.parameters(), agent.target.parameters(), strict=True
        )
    )
    with pytest.raises(ValueError, match="architecture"):
        initialize_agent(
            replace(exp, runner=replace(exp.runner, hidden_layers=(16,))),
            b,
            4,
            policy,
            None,
            distribution,
        )
    with pytest.raises(ValueError, match="role"):
        snapshot(runner, "ghost")
    x = [0.0] * observations.OBSERVATION_SIZE
    for _ in range(8):
        agent.observe(x, 1, 1.0, x, False)
    full = agent.checkpoint_state()
    carry = {
        "optimizer": full["optimizer"],
        "replay": full["replay"],
        "distribution": distribution,
    }
    exp = replace(
        exp,
        training=replace(exp.training, optimizer="restore", replay="retain"),
        runner=replace(exp.runner, learning_rate=0.0001, gamma=0.97),
    )
    same = initialize_agent(exp, b, 4, full, carry, distribution)
    assert len(same.replay) == 8 and same.optimizer.state
    assert same.optimizer.param_groups[0]["lr"] == 0.0001
    other = initialize_agent(exp, b, 4, full, carry, {"phase": "competitive"})
    assert len(other.replay) == 0
    with pytest.raises(ValueError, match="Optimizer"):
        initialize_agent(exp, b, 4, policy, None, distribution)


def test_historical_sampling_and_bound(runner):
    current = snapshot(runner, "runner")
    old = {**current, "identity": "older"}
    state = {"champions": {"runner": current}, "pools": {"runner": [old, current]}}
    cfg = tiny().training
    for scripted, historical, expected in (
        (1.0, 0.0, "scripted"),
        (0.0, 1.0, old),
        (0.0, 0.0, current),
    ):
        selected = choose_opponent(
            "runner",
            state,
            replace(
                cfg, scripted_probability=scripted, historical_probability=historical
            ),
            random.Random(3),
        )
        assert selected is expected or selected == expected
    assert add_history([old, current], old, 1) == [old]


def assert_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_tree(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_tree(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("phase", ["runner", "ghost", "adversarial", "competitive"])
def test_exact_interrupted_phase_resume(tmp_path, runner, phase):
    exp = tiny(
        sample_durations=True, durations=[2,3,4], duration_weights=[.25,.25,.5],
        runner_steps=512,
        ghost_steps=512,
        ghost_stages=["G1"],
        adversarial_rounds=2,
        competitive_rounds=2,
        adversarial_runner_steps=512,
        competitive_runner_steps=512,
    )
    g = tmp_path / "ghost.pt"
    DQNAgent(role="ghost", settings=exp.ghost, device="cpu").save_checkpoint(
        g, include_replay=False
    )
    champs = {"runner": snapshot(runner, "runner"), "ghost": snapshot(g, "ghost")}

    def trainer(root, resume=None):
        return PhaseTrainer(
            exp,
            phase,
            tmp_path / root,
            dict(champs),
            {k: [v] for k, v in champs.items()},
            resume=resume,
        )

    first = trainer("continuous")
    assert first.run() == "complete"
    split = trainer("split")
    episode = split.episode

    def interrupted(*args):
        episode(*args)
        split.request_stop()

    split.episode = interrupted
    assert split.run() == "interrupted"
    path = tmp_path / "split/latest.pt"
    state = torch.load(path, weights_only=True)
    assert state["agent"]["rng"] and state["agent"]["replay"]["size"] > 0
    assert state["agent"]["updates"] > 0
    with pytest.raises(ValueError, match="original phase"):
        PhaseTrainer(
            replace(exp, runner=replace(exp.runner, gamma=0.8)),
            phase,
            tmp_path / "split",
            {},
            {},
            resume=path,
        )
    restored = trainer("split", path)
    assert restored.run() == "complete"
    for role in {a["role"] for a in first.s["reports"]}:

        def final_agent(root):
            return torch.load(
                tmp_path / root / role / "last-training.pt", weights_only=True
            )["agent"]

        assert_tree(final_agent("continuous"), final_agent("split"))
    assert_tree(first.s["champions"], restored.s["champions"])
    assert_tree(first.s["pools"], restored.s["pools"])
    assert first.s["total_steps"] == restored.s["total_steps"]


def test_strict_and_budget_modes(tmp_path, runner):
    opts = [
        "--config",
        "tests/fixtures/short-match.toml",
        "--phase",
        "ghost",
        "--runner-weights",
        runner,
        "--set",
        'training.ghost_stages=["G1"]',
        "--set", "physics.ghost_base_speed=20.0",
        "--set", "training.gate_practice_probability=0.0",
        "--set",
        "training.assess_mastery=true",
    ]
    for mode, want in (("strict", 2), ("budget", 0)):
        root = tmp_path / mode
        assert (
            execute(parsed(*opts, "--progression", mode, "--output-dir", root)) == want
        )
        summary = json.loads((root / "ghost/summary.json").read_text())
        assert not summary["reports"][0]["mastered"]
        assert summary["total_steps"] == 32
        with pytest.raises(ValueError, match="already has"):
            execute(parsed(*opts, "--output-dir", root))


def test_end_to_end_release_and_game(tmp_path, runner, monkeypatch):
    root = tmp_path / "run"
    args = parsed(
        "--phase",
        "all",
        "--config",
        "tests/fixtures/short-match.toml",
        "--runner-weights",
        runner,
        "--output-dir",
        root,
    )
    assert execute(args) == 0
    release = root / "release"
    manifest = verify_files(release)
    assert (
        manifest["observation_version"] == observations.OBSERVATION_VERSION and manifest["verification"]["cpu_reload"]
    )
    assert (
        manifest["held_out"]["mirror"]["rows"][0]["seed"]
        != manifest["validation"]["mirror"]["rows"][0]["seed"]
    )
    for phase in ("adversarial", "competitive"):
        record = json.loads((root / phase / "summary.json").read_text())
        assert [r["role"] for r in record["reports"]] == ["runner", "ghost"]
        assert all(
            r["updates"] > 0 and r["mastered"] is None for r in record["reports"]
        )
        assert all(r["round"] == 1 for r in record["reports"])
        assert (
            execute(parsed("--phase", phase, "--resume", root / phase / "latest.pt"))
            == 0
        )
    cfg = load(release / "config.json").config
    agents = {
        k: FrozenPolicy.from_checkpoint(release / f"{k}.pt", role=k, config=cfg)
        for k in ("runner", "ghost")
    }
    for k, a in agents.items():
        assert (
            not hasattr(a, "target")
            and not hasattr(a, "optimizer")
            and not hasattr(a, "replay")
        )
        assert not any(p.requires_grad for p in a.model.parameters())
        data = torch.load(release / f"{k}.pt", weights_only=True)
        assert not {"optimizer", "replay", "target"} & set(data)
    for mode in GameMode:
        session = MatchSession(cfg, mode, seed=10, **agents)
        assert session.controllers["ghost_0"] is agents["ghost"]
        if mode != GameMode.SOLO:
            assert session.controllers["runner_1"] is agents["runner"]
        if mode == GameMode.SPECTATOR:
            assert session.controllers["runner_0"] is agents["runner"]
        while not session.is_finished:
            session.step(Action.MOVE_UP)
    with zipfile.ZipFile(release / "ghost-chase.zip") as z:
        assert "src/main.py" in z.namelist()
        assert sorted(p for p in z.namelist() if p.endswith(".pt")) == [
            "models/release/ghost.pt",
            "models/release/runner.pt",
        ]
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with pytest.raises(FileNotFoundError):
        run_game(
            profile=release / "config.json",
            verify=True,
            ghost_weights=tmp_path / "missing.pt",
        )
    policy = release / "runner.pt"
    policy.write_bytes(policy.read_bytes() + b"damage")
    with pytest.raises(ValueError, match="hash"):
        verify_files(release)


def test_competitive_paired_slots_and_schema(runner, tmp_path):
    cfg = tiny().config
    p = snapshot(runner, "runner")
    state_before = digest(p)
    result = panel(cfg, [p, "up"], "scripted", [1, 2])
    assert [(r["seed"], r["slot"]) for r in result["rows"]] == [
        (1, 0),
        (1, 1),
        (2, 0),
        (2, 1),
    ]
    assert digest(p) == state_before and observations.OBSERVATION_SIZE == 151


def test_custom_evaluation_without_models(tmp_path):
    args = parsed(
        "--phase",
        "evaluate",
        "--match-runner",
        "random",
        "--competitor",
        "obstacle",
        "--match-ghost",
        "scripted",
        "--config",
        "tests/fixtures/short-match.toml",
        "--output-dir",
        tmp_path,
    )
    assert execute(args) == 0
    assert (
        json.loads((tmp_path / "matchup.json").read_text())["metrics"]["episodes"] == 2
    )


def test_optional_runner_demonstrations_resume(tmp_path, runner):
    exp = tiny(runner_steps=40, imitation_epochs=2)
    exp = replace(exp, config=replace(exp.config, escape=replace(exp.config.escape, enabled=False)))
    data = snapshot(runner, "runner")

    def trainer(name, resume=None):
        return PhaseTrainer(
            exp,
            "runner",
            tmp_path / name,
            {"runner": data},
            {"runner": [data], "ghost": []},
            resume=resume,
        )

    full = trainer("reference")
    full.run()
    split = trainer("restart")
    original = split.episode

    def stop(*args):
        original(*args)
        split.request_stop()

    split.episode = stop
    assert split.run() == "interrupted"
    saved = tmp_path / "restart/latest.pt"
    assert torch.load(saved, weights_only=True)["active"]["labels"].numel() == 30
    resumed = trainer("restart", saved)
    assert resumed.run() == "complete"
    assert full.s["reports"][0]["imitation_updates"] > 0
    assert_tree(
        torch.load(tmp_path / "reference/runner/last-training.pt", weights_only=True)[
            "agent"
        ],
        torch.load(tmp_path / "restart/runner/last-training.pt", weights_only=True)[
            "agent"
        ],
    )


def test_competitive_round_boundary_reuses_frozen_pool(tmp_path, runner):
    exp = tiny(competitive_rounds=2)
    ghost = tmp_path / "g.pt"
    DQNAgent(role="ghost", settings=exp.ghost, device="cpu").save_checkpoint(
        ghost, include_replay=False
    )
    champs = {"runner": snapshot(runner, "runner"), "ghost": snapshot(ghost, "ghost")}
    pool = {k: [p] for k, p in champs.items()}
    trainer = PhaseTrainer(exp, "competitive", tmp_path / "league", champs, pool)
    original = trainer.finish_block

    def stop_after_round(*args):
        original(*args)
        if trainer.s["index"] == 2:
            trainer.request_stop()

    trainer.finish_block = stop_after_round
    assert trainer.run() == "interrupted"
    saved = tmp_path / "league/latest.pt"
    state = torch.load(saved, weights_only=True)
    assert state["index"] == 2 and state["active"] is None
    restored = PhaseTrainer(
        exp, "competitive", tmp_path / "league", {}, {}, resume=saved
    )
    assert restored.run() == "complete"
    assert [r["round"] for r in restored.s["reports"]] == [1, 1, 2, 2]


def test_ghost_bidirectional_apple_priority():
    from src.environment import Apple

    config = load().config
    env = GhostChaseEnvironment(config)
    env.reset(seed=10)
    obs = env.get_observation("ghost_0")
    apples = tuple(
        Apple(entity_id=f"a{i}", position=Vector2(obs.entity.x + dx, 340), radius=10)
        for i, dx in enumerate((-10, -20, -30, 15, 25, 35, 40))
    )
    obs = replace(obs, apples=apples)
    ordered = observations.nearby_apples(obs, config)
    assert [a.x - obs.entity.x for a in ordered] == [-10, 15, -20, 25, -30, 35, 40]
    encoded = observations.encode_observation(obs, config)[
        observations.APPLE_OFFSET : observations.ESCAPE_OFFSET
    ].reshape(6, 3)
    assert encoded[:, 1] * config.world.generation_lookahead == pytest.approx(
        [-10, 15, -20, 25, -30, 35]
    )


def test_abort_is_recorded_once_in_human_playtest_log(tmp_path, monkeypatch):
    import pygame

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    events = iter(
        [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE),
            pygame.event.Event(pygame.QUIT),
        ]
    )
    monkeypatch.setattr(pygame.event, "get", lambda: [next(events)])
    path = tmp_path / "results.jsonl"
    assert run_game(scripted=True, playtest_log=path) == 0
    record = json.loads(path.read_text())
    assert (
        record["human"] == "aborted"
        and record["scripted"]
        and record["mode"] == "competitive"
    )
