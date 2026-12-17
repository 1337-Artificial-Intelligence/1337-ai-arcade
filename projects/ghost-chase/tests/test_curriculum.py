from dataclasses import replace
import random

import pytest
import torch

from src.agents import DQNSettings, RunnerAgent
from src.environment.obstacle_generator import WorldGenerator
from src.training.curriculum import Progress, stages
from src.training.runner_env import DIFFICULTIES, make_env


@pytest.mark.parametrize("stage,difficulty", [(s, d) for s, ds in DIFFICULTIES.items() for d in ds])
def test_stage_environment_and_generation(stage, difficulty):
    for variant in range(2 if stage == "R5" else 1):
        env = make_env(stage, difficulty, variant, 2)
        try:
            obs, info = env.reset(seed=7, options={"world_seed": 123})
            assert info["episode_seed"] == 123
            assert env.observation_space.contains(obs)
            assert bool(env.simulation.state.ghost) == (stage in ("R4", "R5"))
            assert len(env.simulation.state.runners) == 1
            generator = WorldGenerator(env.config, 42)
            sections = [generator.generate_section() for _ in range(40)]
            assert all(s.passages and s.obstacles for s in sections)
            if stage in ("R1", "R2"):
                assert not any(s.apples for s in sections)
            if stage == "R3":
                assert any(len(s.apples) > 1 for s in sections)
        finally:
            env.close()


@pytest.mark.parametrize(
    "override",
    [
        dict(consecutive=0),
        dict(max_steps=1),
        dict(eval_interval=-1),
        dict(gates={}),
        dict(gates={"easy": {"survival": 1.2}}),
        dict(restart_epsilon=1.1),
    ],
)
def test_invalid_spec(override):
    with pytest.raises(ValueError):
        stages({"R1": override})


def test_consecutive_and_exhaustion():
    spec = replace(stages()["R1"], min_steps=3, max_steps=8, min_episodes=2)
    p = Progress(steps=2, episodes=1)
    good = {"easy": dict(penalties_min=2, collision_free=0.5, navigation=0.9)}
    bad = {"easy": dict(good["easy"], penalties_min=20)}
    p.assess(spec, good)
    assert p.successes == 0
    p.steps, p.episodes = 4, 2
    p.assess(spec, good)
    p.assess(spec, good)
    assert p.successes == 1
    p.steps = 6
    p.assess(spec, bad)
    assert p.successes == 0
    p.steps = 8
    p.assess(spec, good)
    assert p.status == "exhausted"
    with pytest.raises(ValueError):
        p.next_stage(None, stages())


@pytest.mark.parametrize("reset", [True, False])
def test_transition_preserves_learning_and_restarts_exploration(reset):
    defs = stages({"R2": dict(reset_replay=reset, restart_epsilon=0.7)})
    agent = RunnerAgent(
        settings=DQNSettings(
            batch_size=2,
            replay_capacity=4,
            warmup_steps=2,
            epsilon_decay_steps=1,
            optimization_interval=1,
        ),
        device="cpu",
    )
    x = torch.zeros(agent.observation_size).numpy()
    for i in range(3):
        agent.observe(x, 1, 1.0, x, False)
    weights = agent.online.network[0].weight.clone()
    opt = agent.optimizer
    p = Progress(status="mastered").next_stage(agent, defs)
    assert (p.stage, p.steps, p.episodes, p.successes) == ("R2", 0, 0, 0)
    assert len(agent.replay) == (0 if reset else 3)
    assert agent.decisions == 3 and agent.updates == 2 and agent.epsilon == 0.7
    assert agent.optimizer is opt and torch.equal(agent.online.network[0].weight, weights)
    assert torch.equal(agent.target.network[0].weight, weights)


def test_layout_sampling_and_hard_gate():
    spec = stages()["R5"]
    p = Progress("R5", steps=10)

    def draws():
        rng = random.Random(1)
        return [p.training_layout(rng, spec) for _ in range(40)]

    assert draws() == draws() and len(set(draws())) == 6
    result = {d: dict(survival=1, penalties_min=0, apples_min=20) for d in DIFFICULTIES["R5"]}
    assert spec.passed(result)
    score = spec.score(result)
    result["hard"]["survival"] = 0
    assert not spec.passed(result) and spec.score(result) < score


def test_stage_environment_overrides_are_validated_and_applied():
    from src.training.runner_env import runner_config

    spec = stages({"R1": {"env_overrides": {"game": {"match_duration_seconds": 9}}}})["R1"]
    assert (
        runner_config("R1", "easy", overrides=spec.env_overrides).game.match_duration_seconds == 9
    )
    with pytest.raises(ValueError):
        stages({"R1": {"env_overrides": {"world": {"min_passage_height": 1}}}})
