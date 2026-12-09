from copy import deepcopy

import numpy as np
import torch

from src.agents import RunnerAgent
from src.training.evaluation import evaluate, BASELINES
from src.training.runner_env import evaluation_seeds, SEED_SPAN
from src.training.curriculum import stages


def test_validation_isolated_from_all_training_streams():
    agent = RunnerAgent(device="cpu")
    before = deepcopy(agent.checkpoint_state())
    seeds = evaluation_seeds(42, 2, "validation")
    a = evaluate("R1", seeds, agent)
    assert a == evaluate("R1", seeds, agent.freeze())
    assert before["rng"] == agent.checkpoint_state()["rng"]
    assert before["replay"]["rng"] == agent.replay.state_dict()["rng"]
    assert torch.equal(torch.get_rng_state(), before["torch_rng"])
    assert agent.decisions == agent.updates == len(agent.replay) == 0 and agent.epsilon == 1
    assert all(torch.equal(v, before["online"][k]) for k, v in agent.online.state_dict().items())
    assert set(seeds).isdisjoint(evaluation_seeds(42, 5, "test"))
    assert min(seeds) >= SEED_SPAN


def test_paired_baselines_and_capture_accounting():
    seeds = evaluation_seeds(42, 2, "validation")
    rows = {p: evaluate("R1", seeds, p)["easy"] for p in BASELINES}
    for row in rows.values():
        assert row["episodes"] == 2 and row["decisions"] == sum(row["actions"]) == 480
        assert row["ticks"] == 1920 and row["survival"] is None
        assert np.isclose(row["reward"], row["reward_components"]["total"])
    assert rows["stay"]["actions"] == [0, 480, 0]
    assert rows["scripted"]["navigation"] > rows["random"]["navigation"]
    for d, row in evaluate("R5", seeds, "stay").items():
        assert row["capture"] + row["survival"] == 1
        assert row["distance_mean"] >= row["distance_min"] >= 0
        assert 0 < row["survival_median"] <= 90


def test_apple_policy_selection_requires_safe_navigation():
    spec = stages()["R3"]
    safe = {"normal": dict(penalties_min=3, apples_min=12)}
    reckless = {"normal": dict(penalties_min=15, apples_min=40)}
    assert spec.passed(safe) and not spec.passed(reckless)
    assert spec.score(safe) > spec.score(reckless)
