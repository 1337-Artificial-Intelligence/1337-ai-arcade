import pytest
import torch

from src.agents import FrozenPolicy
from src.training.checkpoint_manager import Checkpoints
from src.training.trainer import RunnerTrainer
from tests.test_training import small_trainer


def test_checkpoint_boundary_equivalence_and_retention(tmp_path):
    direct = small_trainer(tmp_path / "direct")
    split = small_trainer(tmp_path / "split")
    try:
        direct.run(episodes=3)
        split.run(episodes=1)
        data = Checkpoints.read(split.checkpoints.root / "latest.pt")
        resumed = RunnerTrainer.restore(data, "cpu", split.checkpoints, split.log)
        resumed.run(episodes=2)
        assert (
            direct.progress == resumed.progress
            and direct.maps.getstate() == resumed.maps.getstate()
        )
        assert (
            direct.layouts.getstate() == resumed.layouts.getstate()
            and resumed.run_id == split.run_id
        )
        assert direct.episodes == resumed.episodes == 3 and direct.recent == resumed.recent
        a, b = direct.agent.checkpoint_state(), resumed.agent.checkpoint_state()
        for key in ("decisions", "updates", "target_syncs", "exploration_origin", "rng"):
            assert a[key] == b[key]
        for group in ("online", "target"):
            assert all(torch.equal(v, b[group][k]) for k, v in a[group].items())
        assert a["replay"]["rng"] == b["replay"]["rng"]
        assert all(
            torch.equal(x, b["replay"]["arrays"][k]) for k, x in a["replay"]["arrays"].items()
        )
        assert len(list((resumed.checkpoints.root / "checkpoints").glob("*.pt"))) == 2
        policy = resumed.checkpoints.root / "stages/R1/best.pt"
        with pytest.raises(ValueError, match="resumable"):
            Checkpoints.read(policy)
        frozen = FrozenPolicy.from_checkpoint(policy, role="runner")
        from src.training.runner_env import make_env

        env = make_env("R4", "easy")
        try:
            env.reset(seed=1)
            assert 0 <= frozen.select_action(env.simulation.get_observation("runner_0")) < 3
        finally:
            env.close()
        with pytest.raises(ValueError, match="environment"):
            RunnerTrainer.restore(
                dict(data, environment="old"), "cpu", split.checkpoints, split.log
            )
        data["agent"]["observation_version"] = 3
        with pytest.raises(ValueError, match="observation_version"):
            RunnerTrainer.restore(data, "cpu", split.checkpoints, split.log)
    finally:
        direct.log.close()
        split.log.close()


def test_atomic_replacement_on_failure(tmp_path, monkeypatch):
    from src.agents.dqn import atomic_save

    path = tmp_path / "latest.pt"
    atomic_save({"v": 1}, path)

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        atomic_save({"v": 2}, path)
    assert torch.load(path, weights_only=True) == {"v": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_exhausted_stage_requires_explicit_extension(tmp_path):
    import json
    from src.training.train_runner import train, parser

    spec = tmp_path / "curriculum.json"
    spec.write_text(
        json.dumps({"R1": dict(min_steps=1, max_steps=10, eval_episodes=1, consecutive=3)})
    )
    args = [
        "--device",
        "cpu",
        "--curriculum",
        str(spec),
        "--max-steps",
        "20",
        "--no-tensorboard",
        "--output-dir",
        str(tmp_path / "m"),
        "--log-dir",
        str(tmp_path / "log"),
    ]
    assert train(parser().parse_args(args))["status"] == "exhausted"
    resume = ["--resume", str(tmp_path / "m/latest.pt"), "--max-steps", "20"]
    assert train(parser().parse_args(resume))["steps"] == 10
    result = train(parser().parse_args(resume + ["--extend-stage-steps", "8"]))
    assert (result["steps"], result["status"], result["mastered"]) == (18, "exhausted", [])


def test_resume_from_mastered_boundary_enters_next_stage_exactly_once(tmp_path):
    overrides = dict(
        min_steps=1,
        min_episodes=1,
        max_steps=240,
        consecutive=1,
        gates={"easy": {"penalties_min": 1000}},
    )
    trainer = small_trainer(tmp_path, overrides)
    try:
        trainer.run(episodes=1)
        manager = trainer.checkpoints
        data = manager.read(manager.root / "stages/R1/boundary.pt")
        assert data["progress"]["status"] == "mastered"
        restored = RunnerTrainer.restore(data, "cpu", manager, trainer.log)
        restored.run(max_steps=4)
        assert restored.mastered == ["R1"] and restored.progress.stage == "R2"
        assert restored.progress.steps == len(restored.agent.replay) == 4
        assert restored.agent.exploration_origin == 240
        assert restored.agent.target_syncs == trainer.agent.target_syncs + 1
        assert restored.agent.updates == trainer.agent.updates
        assert "R1" in restored.best
        assert restored.run_id == trainer.run_id
    finally:
        trainer.log.close()
