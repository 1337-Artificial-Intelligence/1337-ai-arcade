"""Headless curriculum runner pretraining. Budgets apply to this invocation."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import signal
from uuid import uuid4

import torch

from src.agents import DQNSettings, RunnerAgent
from .checkpoint_manager import Checkpoints
from .curriculum import stages
from .metrics import MetricLog
from .runner_env import DIFFICULTIES
from .trainer import RunnerTrainer, RunSettings


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"))
    p.add_argument("--threads", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--episodes", type=int, help="Additional episodes, including externally truncated episodes"
    )
    p.add_argument("--max-steps", type=int, help="Additional transitions, a hard limit")
    p.add_argument("--stage", choices=DIFFICULTIES)
    p.add_argument("--resume", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--log-dir", type=Path)
    p.add_argument("--fixed-stage", action="store_true", default=None)
    p.add_argument(
        "--curriculum", type=Path, help="JSON object of stage-specific dataclass overrides"
    )
    p.add_argument(
        "--extend-stage-steps", type=int, help="Explicit additional budget for an exhausted stage"
    )
    p.add_argument("--eval-interval", type=int, help="Training decisions between validation runs")
    p.add_argument("--eval-episodes", type=int, help="Validation maps per difficulty")
    p.add_argument("--checkpoint-interval", type=int, help="Episodes between resumable snapshots")
    p.add_argument("--retention", type=int, help="Number of periodic snapshots")
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=None)
    for name in ("learning-rate", "epsilon-start", "epsilon-min", "gamma"):
        p.add_argument("--" + name, type=float)
    for name in (
        "batch-size",
        "replay-capacity",
        "warmup-steps",
        "epsilon-decay-steps",
        "target-update-interval",
        "optimization-interval",
    ):
        p.add_argument("--" + name, type=int)
    p.add_argument("--hidden-layers", type=int, nargs="+")
    return p


@contextmanager
def output_lock(root):
    import os

    root.mkdir(exist_ok=True, parents=True)
    with (root / ".trainer.lock").open("a") as f:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            raise ValueError("Another trainer is using this output directory.") from exc
        yield


def train(args):
    data = Checkpoints.read(args.resume) if args.resume else None
    previous = data["execution"] if data else {}
    root = args.output_dir or (Path(previous["output"]) if data else Path("models/runner"))
    root = root.resolve()
    device = args.device or previous.get("device", "auto")
    threads = args.threads if args.threads is not None else previous.get("threads", 1)
    retention = args.retention if args.retention is not None else previous.get("retention", 2)
    tb = args.tensorboard if args.tensorboard is not None else previous.get("tensorboard", True)
    if threads < 1:
        raise ValueError("Thread count must be positive.")
    for value in (args.episodes, args.max_steps, args.extend_stage_steps):
        if value is not None and value < 1:
            raise ValueError("Budgets must be positive.")
    torch.set_num_threads(threads)
    dqn = {
        k: v
        for k, v in vars(args).items()
        if k in DQNSettings.__dataclass_fields__ and v is not None
    }
    if "hidden_layers" in dqn:
        dqn["hidden_layers"] = tuple(dqn["hidden_layers"])
    if data and (
        dqn
        or any(
            v is not None
            for v in (
                args.seed,
                args.curriculum,
                args.stage,
                args.eval_interval,
                args.eval_episodes,
                args.fixed_stage,
                args.checkpoint_interval,
            )
        )
    ):
        raise ValueError(
            "Resume restores seed, curriculum, checkpoint interval and DQN settings. "
            "Use --extend-stage-steps to continue an exhausted stage."
        )
    if args.extend_stage_steps and (not data or data["progress"]["status"] != "exhausted"):
        raise ValueError("Only an exhausted checkpoint can receive an extension.")
    run_id = data["run_id"] if data else uuid4().hex
    log_dir = args.log_dir or (
        Path(previous["log_dir"])
        if data and root == Path(previous["output"])
        else (root / "logs" if data else Path("runs") / run_id)
    )
    with output_lock(root):
        if data and args.resume.resolve() == root / "latest.pt":
            # Re-read under the writer lock if a previous trainer finished
            # between discovery of the output directory and lock acquisition.
            data = Checkpoints.read(args.resume)
        files = list(root.rglob("*.pt"))
        if files and (not data or args.resume.resolve() != root / "latest.pt"):
            raise ValueError(
                "Existing policies/checkpoints in output directory. Resume its latest.pt "
                "or select a fresh --output-dir."
            )
        checkpoints = Checkpoints(root, retention)
        log = MetricLog(log_dir, tb)
        try:
            if data:
                trainer = RunnerTrainer.restore(data, device, checkpoints, log)
                if args.extend_stage_steps:
                    spec = trainer.spec
                    trainer.definitions[spec.name] = replace(
                        spec, max_steps=spec.max_steps + args.extend_stage_steps
                    )
                    trainer.progress.status = "training"
            else:
                overrides = json.loads(args.curriculum.read_text()) if args.curriculum else {}
                definitions = stages(overrides)
                ev = {
                    k: getattr(args, k)
                    for k in ("eval_episodes", "eval_interval")
                    if getattr(args, k) is not None
                }
                definitions = {k: replace(s, **ev) for k, s in definitions.items()}
                settings = RunSettings(
                    seed=42 if args.seed is None else args.seed,
                    fixed=bool(args.fixed_stage),
                    checkpoint_interval=100
                    if args.checkpoint_interval is None
                    else args.checkpoint_interval,
                )
                agent = RunnerAgent(settings=DQNSettings(**dqn), device=device, seed=settings.seed)
                trainer = RunnerTrainer(
                    agent, definitions, settings, checkpoints, log, args.stage or "R1"
                )
                trainer.run_id = run_id
            trainer.execution = dict(
                device=str(trainer.agent.device),
                threads=threads,
                retention=retention,
                tensorboard=tb,
                output=str(root),
                log_dir=str(log_dir.resolve()),
            )
            trainer.log.write(
                "run_start",
                trainer.agent.decisions,
                run_id=run_id,
                **trainer.execution,
                episode_budget=args.episodes,
                step_budget=args.max_steps,
            )
            original = signal.signal(signal.SIGINT, trainer.request_stop)
            try:
                episodes = (
                    10_000 if args.episodes is None and args.max_steps is None else args.episodes
                )
                return trainer.run(episodes, args.max_steps)
            finally:
                signal.signal(signal.SIGINT, original)
        finally:
            log.close()


def main(argv=None):
    p = parser()
    try:
        report = train(p.parse_args(argv))
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
