import json
import signal

import pytest
import torch

from src.agents import DQNSettings, RunnerAgent
from src.training.checkpoint_manager import Checkpoints
from src.training.curriculum import stages
from src.training.metrics import MetricLog
from src.training.train_runner import parser, train
from src.training.trainer import RunnerTrainer, RunSettings


def small_trainer(tmp, overrides=None):
    torch.set_num_threads(1)
    spec = dict(eval_episodes=1, eval_interval=240)
    spec.update(overrides or {})
    definitions = stages({"R1": spec, "R2": dict(eval_episodes=1)})
    agent = RunnerAgent(
        device="cpu",
        settings=DQNSettings(
            hidden_layers=(12,),
            batch_size=4,
            replay_capacity=512,
            warmup_steps=8,
            optimization_interval=4,
        ),
    )
    log = MetricLog(tmp / "log", False)
    return RunnerTrainer(
        agent, definitions, RunSettings(checkpoint_interval=1), Checkpoints(tmp / "model", 2), log
    )


def test_transition_accounting_and_final_observations(tmp_path):
    trainer = small_trainer(tmp_path)
    try:
        trainer.run(max_steps=250)
        buf = trainer.agent.replay.state_dict()["arrays"]
        assert trainer.agent.updates == 61 and trainer.episodes == 2
        assert buf["terminated"].sum() == 1 and buf["terminated"][239]
        assert buf["truncated"].sum() == 1 and buf["truncated"][249]
        assert buf["next_observations"][239, 7] == 0 and buf["observations"][240, 7] == 1
        assert 0 < buf["next_observations"][249, 7] < 1
        assert trainer.ticks == 1000
        rows = [
            json.loads(line) for line in (tmp_path / "log/metrics.jsonl").read_text().splitlines()
        ]
        episodes = [r for r in rows if r["event"] == "episode"]
        assert len({r["map_seed"] for r in episodes}) == 2
        assert episodes[-1]["rolling"]["decisions"] == 250
        assert sum(episodes[-1]["rolling"]["actions"]) == 250
    finally:
        trainer.log.close()


def test_mastery_and_stage_budget_exhaustion(tmp_path):
    easy = dict(min_steps=1, min_episodes=1, max_steps=240, consecutive=1)
    trainer = small_trainer(tmp_path / "a", dict(easy, gates={"easy": {"penalties_min": 1000}}))
    try:
        trainer.run(max_steps=244)
        assert trainer.mastered == ["R1"] and trainer.progress.stage == "R2"
        assert len(trainer.agent.replay) == 4 and trainer.agent.decisions == 244
        assert (trainer.checkpoints.root / "stages/R1/boundary.pt").exists()
    finally:
        trainer.log.close()
    trainer = small_trainer(
        tmp_path / "b", dict(easy, gates={"easy": {"mean_longest_streak": 1000}})
    )
    try:
        result = trainer.run(max_steps=500)
        assert result["steps"] == 240 and result["status"] == "exhausted" and not result["mastered"]
        assert (trainer.checkpoints.root / "latest.pt").exists()
    finally:
        trainer.log.close()


def test_cli_interrupt_finishes_current_episode_and_resumes(tmp_path, monkeypatch):
    args = [
        "--device",
        "cpu",
        "--output-dir",
        str(tmp_path / "models"),
        "--log-dir",
        str(tmp_path / "logs"),
        "--eval-episodes",
        "1",
        "--episodes",
        "3",
        "--batch-size",
        "8",
        "--warmup-steps",
        "8",
        "--replay-capacity",
        "64",
        "--no-tensorboard",
    ]
    original = RunnerAgent.select_action

    def interrupt(self, obs):
        if self.decisions == 5:
            signal.raise_signal(signal.SIGINT)
        return original(self, obs)

    monkeypatch.setattr(RunnerAgent, "select_action", interrupt)
    report = train(parser().parse_args(args))
    assert report["interrupted"] and report["steps"] == 240 and report["episodes"] == 1
    with pytest.raises(ValueError, match="Existing"):
        train(parser().parse_args(args))
    resume = ["--resume", str(tmp_path / "models/latest.pt"), "--episodes", "1"]
    assert train(parser().parse_args(resume))["steps"] == 480
    with pytest.raises(ValueError, match="Resume restores"):
        train(parser().parse_args(resume + ["--learning-rate", ".1"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_real_cuda_runner(tmp_path):
    args = [
        "--device",
        "cuda",
        "--max-steps",
        "12",
        "--batch-size",
        "4",
        "--warmup-steps",
        "4",
        "--replay-capacity",
        "32",
        "--eval-episodes",
        "1",
        "--no-tensorboard",
        "--output-dir",
        str(tmp_path / "m"),
        "--log-dir",
        str(tmp_path / "logs"),
    ]
    assert train(parser().parse_args(args))["updates"] == 3


@pytest.mark.integration
@pytest.mark.slow
def test_runner_learning_on_validation_maps(tmp_path):
    """A short real-environment learning regression on the paired R1 panel."""
    args = [
        "--device",
        "cpu",
        "--threads",
        "1",
        "--seed",
        "42",
        "--max-steps",
        "12000",
        "--eval-interval",
        "12000",
        "--eval-episodes",
        "24",
        "--batch-size",
        "128",
        "--warmup-steps",
        "2000",
        "--epsilon-decay-steps",
        "80000",
        "--replay-capacity",
        "50000",
        "--output-dir",
        str(tmp_path / "models"),
        "--log-dir",
        str(tmp_path / "logs"),
        "--tensorboard",
    ]
    assert train(parser().parse_args(args))["updates"] == 2501
    rows = [json.loads(line) for line in (tmp_path / "logs/metrics.jsonl").read_text().splitlines()]
    initial, trained = [r["results"]["easy"] for r in rows if r["event"] == "validation"]
    assert trained["penalties_min"] < initial["penalties_min"]
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(tmp_path / "logs")).Reload()
    assert events.Scalars("validation/results/easy/penalties_min")[-1].step == 12000
