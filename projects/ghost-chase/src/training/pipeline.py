"""Train, compare and release the club fair agents. Run with --help for options."""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
from pathlib import Path

import torch

from .experiment import assignment, load, resolve
from .fair_trainer import PhaseTrainer, add_history, blocks, json_file, runner_skills
from .match_evaluation import duration_panel, select_initial
from .policies import candidates, snapshot, policy_snapshot
from .release import evaluate_pairs, package, sha256
from .runner_env import evaluation_seeds

PHASES = ("runner", "ghost", "adversarial", "competitive", "evaluate", "release")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=(*PHASES, "all"), default="all")
    p.add_argument("--config", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"))
    p.add_argument("--progression", choices=("budget", "strict"))
    for key in ("threads", "seed", "max-steps", "episodes", "rounds"):
        p.add_argument("--" + key, type=int)
    p.add_argument("--set", action="append", default=[], metavar="GROUP.FIELD=VALUE")
    p.add_argument("--duration", type=int, help="Fix the episode and evaluation duration in seconds.")
    p.add_argument("--resume", type=Path)
    p.add_argument("--runner-weights", type=Path)
    p.add_argument("--ghost-weights", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--release-dir", type=Path)
    p.add_argument(
        "--assessment-seed", type=int, help="Independent final held-out panel base seed"
    )
    p.add_argument(
        "--match-runner",
        help="Named baseline or trusted runner checkpoint for a custom evaluation",
    )
    p.add_argument("--match-ghost", help="scripted or a trusted ghost checkpoint")
    p.add_argument("--competitor", help="Optional second runner for custom evaluation")
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--dry-run", action="store_true")
    return p


def experiment(args, saved=None):
    overrides = [assignment(x) for x in args.set]
    if args.duration is not None:
        overrides.extend([("environment.match_duration_seconds", args.duration), ("training.sample_durations", False)])
    for name in ("device", "threads", "seed", "progression"):
        if getattr(args, name) is not None:
            overrides.append(("training." + name, getattr(args, name)))
    if args.episodes is not None:
        key = (
            "evaluation_episodes"
            if args.phase in ("release", "evaluate")
            else "max_episodes"
        )
        overrides.append(("training." + key, args.episodes))
    for phase in PHASES[:4] if args.phase == "all" else (args.phase,):
        if args.rounds is not None and phase in ("adversarial", "competitive"):
            overrides.append((f"training.{phase}_rounds", args.rounds))
        if args.max_steps is not None and phase in PHASES[:4]:
            for suffix in (
                ("steps",)
                if phase in ("runner", "ghost")
                else ("runner_steps", "ghost_steps")
            ):
                overrides.append((f"training.{phase}_{suffix}", args.max_steps))
    if args.rounds is not None and args.phase not in (
        "all",
        "competitive",
        "adversarial",
    ):
        raise ValueError("--rounds applies to alternating phases.")
    if args.max_steps is not None and args.phase in ("release", "evaluate"):
        raise ValueError("--max-steps applies to training phases.")
    if saved and not args.config:
        return resolve(saved, overrides)
    return load(args.config or "configs/club-fair.toml", overrides)


def prior_paths(root, phase, role):
    phases = PHASES[: min(PHASES.index(phase), 4)]
    return [path for old in phases if (path := root / old / role / "best.pt").is_file()]


def legacy_selection(exp):
    sources = candidates("models/runner", "runner")
    if not sources and Path("models/release/runner.pt").is_file():
        sources = [
            ("models/release/runner.pt", snapshot("models/release/runner.pt", "runner"))
        ]
    return select_initial(
        exp,
        sources,
        evaluation_seeds(
            exp.training.seed, exp.training.evaluation_episodes, "validation"
        ),
    )


def initial(exp, phase, args, root, folder):
    champs, pools, carry = {}, {"runner": [], "ghost": []}, {}
    for role in ("runner", "ghost"):
        explicit = getattr(args, role + "_weights")
        prior = prior_paths(root, phase, role)
        # In an all run explicit weights initialize the independent phases; subsequent
        # phases receive the selected winners of the immediately preceding training.
        path = (
            prior[-1] if prior and (args.phase == "all" or not explicit) else explicit
        )
        if phase == "runner" and role == "ghost" and not exp.training.ghost_opponents:
            continue
        if (
            not path
            and phase == "ghost"
            and role == "runner"
            and "G4" not in exp.training.ghost_stages
        ):
            continue
        if path:
            policy = snapshot(path, role)
        elif phase == "runner" and role == "ghost":
            path = Path(exp.training.ghost_opponents[0])
            policy = snapshot(path, role)
        elif role == "runner" and phase == "runner" and not any(Path("models/runner").rglob("*.pt")) and not Path("models/release/runner.pt").exists():
            continue  # Fresh seeded DQN initialization in PhaseTrainer.begin.
        elif role == "runner":
            policy, comparison = legacy_selection(exp)
            json_file(folder / "initialization.json", comparison)
            path = Path(policy["source"])
        elif phase == "ghost":
            continue
        else:
            raise ValueError(
                "A learned ghost is required. Train --phase ghost or supply --ghost-weights."
            )
        champs[role] = policy
        extras = list(getattr(exp.training, role + "_opponents"))
        for prior_path in prior:
            prev = torch.load(
                prior_path.parents[1] / "latest.pt",
                weights_only=True,
                map_location="cpu",
            )
            for old in prev["pools"][role]:
                historical = policy_snapshot(old, old["source"], role)
                pools[role] = add_history(pools[role], historical, exp.training.pool_size)
            if prior_path == path and prev.get("observation_version") == policy["observation_version"]:
                carry[role] = prev["carry"].get(role)
        for extra in extras:
            pools[role] = add_history(
                pools[role], snapshot(extra, role), exp.training.pool_size
            )
        if role not in carry and (
            exp.training.optimizer == "restore"
            or exp.training.replay == "retain"
            or not exp.training.restart_exploration
        ):
            raw = torch.load(path, weights_only=True, map_location="cpu")
            agent = raw.get("agent", raw)
            if agent.get("observation_version") != policy["observation_version"]:
                if exp.training.optimizer == "restore":
                    raise ValueError("Reset the optimizer when migrating input weights.")
            elif agent and "optimizer" in agent:
                carry[role] = {
                    **{k: agent[k] for k in ("optimizer", "replay")},
                    "distribution": raw.get("distribution"),
                }
                elapsed = agent["decisions"] - agent["exploration_origin"]
                carry[role]["exploration_elapsed"] = elapsed
                carry[role]["exploration_start"] = agent["exploration_start"]
                decay = min(1, elapsed / agent["settings"]["epsilon_decay_steps"])
                carry[role]["epsilon"] = (1 - decay) * agent[
                    "exploration_start"
                ] + decay * agent["settings"]["epsilon_min"]
        pools[role] = add_history(pools[role], policy, exp.training.pool_size)
    return champs, pools, carry


def training(exp, phase, args, root, resume):
    folder = root / phase
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and (folder / "latest.pt").exists():
            raise ValueError(
                f"{folder} already has a checkpoint. Use --resume or a fresh --output-dir."
            )
        if resume and resume.resolve() != (folder / "latest.pt").resolve():
            raise ValueError(
                "Resume from the phase's latest.pt in its original output directory."
            )
        champs, pools, carry = (
            ({}, {}, {}) if resume else initial(exp, phase, args, root, folder)
        )
        if (not resume and phase in ("competitive","adversarial") and exp.training.assess_mastery
                and exp.training.progression=="strict"):
            seeds = evaluation_seeds(exp.training.seed, exp.training.evaluation_episodes, "validation")
            runner_score, skills = runner_skills(exp, champs["runner"], ("R1","R2","R3","R4","R5","R6"), seeds)
            ghost = duration_panel(exp, ["scripted"], champs["ghost"], seeds)
            eligible = runner_score[0] >= 1 and all(
                m["capture_rate"] >= exp.training.ghost_capture_threshold
                and m["field_capture_rate"] >= exp.training.ghost_field_capture_threshold
                for m in ghost["by_duration"].values())
            json_file(folder / "independent-validation.json", dict(eligible=eligible, runner=skills,ghost=ghost))
            if not eligible:
                return "unmastered"
        trainer = PhaseTrainer(
            exp, phase, folder, champs, pools, carry=carry, resume=resume
        )
        if not resume and args.phase == "all":
            trainer.s["pipeline_inputs"] = {
                role: {"path": str(path.resolve()), "sha256": sha256(path)}
                for role in ("runner", "ghost")
                if (path := getattr(args, role + "_weights")) is not None
            }
        previous = signal.signal(signal.SIGINT, trainer.request_stop)
        try:
            return trainer.run()
        finally:
            signal.signal(signal.SIGINT, previous)


def available(exp, args, root, role):
    explicit = getattr(args, role + "_weights")
    paths = (
        [explicit]
        if explicit and args.phase != "all"
        else prior_paths(root, "evaluate", role)
    )
    if not paths and explicit:
        paths = [explicit]
    paths += list(getattr(exp.training, role + "_opponents"))
    bundled = Path("models/release") / f"{role}.pt"
    if not paths and bundled.is_file():
        paths = [bundled]
    if not paths:
        raise ValueError(f"No trained {role} for evaluation. Set --{role}-weights.")
    result = {}
    for path in paths:
        p = Path(path)
        policy = snapshot(p, role)
        result.setdefault(policy["identity"], policy)
        if p in prior_paths(root, "evaluate", role):
            # Validation winners and end-of-round candidates can play quite
            # differently as pairs. Include both without promoting weaker incumbents.
            last = p.with_name("last-training.pt")
            if last.is_file():
                candidate = snapshot(last, role)
                result.setdefault(candidate["identity"], candidate)
            state = torch.load(
                p.parents[1] / "latest.pt", map_location="cpu", weights_only=True
            )
            for old in state["pools"][role]:
                old = policy_snapshot(old, old["source"], role)
                result.setdefault(
                    old["identity"],
                    {**old, "source_checkpoint": str(p.parents[1] / "latest.pt")},
                )
    return list(result.values())


def execute(args):
    saved = None
    if args.assessment_seed is not None and (
        args.phase not in ("all", "release") or not 0 <= args.assessment_seed < 2**30
    ):
        raise ValueError(
            "--assessment-seed requires release/all and a seed in [0,2**30)."
        )
    custom = any((args.match_runner, args.match_ghost, args.competitor))
    if custom and (
        args.phase != "evaluate" or not args.match_runner or not args.match_ghost
    ):
        raise ValueError(
            "Custom evaluation needs --phase evaluate, --match-runner and --match-ghost."
        )
    if args.split != "validation" and not custom:
        raise ValueError(
            "--split applies to custom matches. Release selection always uses validation."
        )
    phases = list(PHASES) if args.phase == "all" else [args.phase]
    if args.resume:
        if args.runner_weights or args.ghost_weights:
            raise ValueError(
                "Resume restores the checkpoint's frozen pool. Weights are for new experiments."
            )
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved.get("pipeline_version") != 1 or saved["phase"] not in phases:
            raise ValueError("Expected a matching full pipeline checkpoint.")
        from src.environment.observations import OBSERVATION_VERSION
        if saved.get("observation_version") != OBSERVATION_VERSION:
            raise ValueError("Exact resume requires the same observation schema. Use --runner-weights or --ghost-weights to migrate.")
        phases = phases[phases.index(saved["phase"]) :]
        if (
            args.phase == "all"
            and saved["phase"] == "runner"
            and "ghost" in saved.get("pipeline_inputs", {})
        ):
            pending = saved["pipeline_inputs"]["ghost"]
            if sha256(pending["path"]) != pending["sha256"]:
                raise ValueError(
                    "Pending ghost initialization has changed since the pipeline started."
                )
            args.ghost_weights = Path(pending["path"])
    exp = experiment(args, saved and saved["resolved"])
    if saved and exp.resolved() != resolve(saved["resolved"]).resolved():
        raise ValueError("Exact resume requires identical resolved settings.")
    root = args.output_dir or (
        args.resume.parents[1] if args.resume else Path("runs/club-fair")
    )
    if args.dry_run:
        print(
            json.dumps(
                {"output": str(root), "phases": phases, "resolved": exp.resolved()},
                indent=2,
            )
        )
        for phase in phases:
            if phase in PHASES[:4]:
                blocks(exp, phase)
        return 0
    torch.set_num_threads(exp.training.threads)
    if custom:

        def spec(value, role):
            return snapshot(value, role) if Path(value).is_file() else value

        runners = [spec(args.match_runner, "runner")]
        if args.competitor:
            runners.append(spec(args.competitor, "runner"))
        seeds = evaluation_seeds(
            exp.training.seed, exp.training.evaluation_episodes, args.split
        )
        result = duration_panel(
            exp,
            runners,
            spec(args.match_ghost, "ghost"),
            seeds,
            device=exp.training.device,
        )
        json_file(
            root / "matchup.json",
            dict(
                split=args.split,
                seeds=seeds,
                resolved=exp.resolved(),
                runner=args.match_runner,
                ghost=args.match_ghost,
                competitor=args.competitor,
                metrics=result,
            ),
        )
        print(
            f"{root / 'matchup.json'}: {result['episodes']} games, median {result['seconds_median']:.2f}s, "
            f"{result['decisions_s']:.0f} decisions/s"
        )
        return 0
    selected = None
    for phase in phases:
        if phase in PHASES[:4]:
            status = training(
                exp,
                phase,
                args,
                root,
                args.resume if saved and phase == saved["phase"] else None,
            )
            if status != "complete":
                print(f"{phase}: {status}", flush=True)
                return 130 if status == "interrupted" else 2
        else:
            if selected is None:
                runners = available(exp, args, root, "runner")
                ghosts = available(exp, args, root, "ghost")
                report_file = root / "evaluation.json"
                if phase == "release" and report_file.is_file():
                    report = json.loads(report_file.read_text())
                    expected = {p["identity"]: p["source"] for p in [*runners, *ghosts]}
                    if (
                        report.get("selected") and report.get("selection_version") == 2
                        and report.get("resolved") == json.loads(json.dumps(exp.resolved()))
                        and report["candidates"] == expected
                    ):
                        winner = report["selected"]
                        selected = (
                            next(
                                p for p in runners if p["identity"] == winner["runner"]
                            ),
                            next(p for p in ghosts if p["identity"] == winner["ghost"]),
                            report,
                        )
                if selected is None:
                    selected = evaluate_pairs(exp, runners, ghosts, report_file)
            if phase == "release":
                dest = args.release_dir or root / "release"
                package(exp, *selected, dest, assessment_seed=args.assessment_seed)
                print(f"Verified CPU release: {dest}", flush=True)
    return 0


def main(argv=None):
    p = parser()
    try:
        return execute(p.parse_args(argv))
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        p.exit(1, f"Ghost Chase: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
