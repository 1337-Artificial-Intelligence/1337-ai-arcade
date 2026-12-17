"""Evaluate policy pairs, then verify and publish a portable CPU inference package."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import torch

from src.environment.observations import ESCAPE_FEATURES, ESCAPE_OFFSET, OBSERVATION_SIZE, OBSERVATION_VERSION
from .fair_trainer import json_file, runner_skills
from .experiment import load
from .match_evaluation import duration_panel
from .policies import digest, lightweight, snapshot
from .runner_env import evaluation_seeds


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def event_score(t, mirror, proxy):
    # Compare like-for-like on common maps. Penalize early gifts to the proxy runner,
    # timeout-only games, and large differences between slots in identical-policy play.
    seconds = (mirror["seconds_median"] + proxy["seconds_median"]) / 2
    duration_error = abs(math.log((1 + seconds) / (1 + t.target_match_seconds)))
    early_gifts = (
        sum(
            "runner_" + str(r["slot"]) in r["captured"]
            and r["seconds"] < t.target_match_seconds / 4
            for r in proxy["rows"]
        )
        / proxy["episodes"]
    )
    return -(
        duration_error
        + early_gifts
        + abs(mirror["no_capture_rate"] - t.target_timeout_rate)
        + abs(mirror["slot_capture_rates"][0] - mirror["slot_capture_rates"][1])
    )


def evaluate_pairs(exp, runners, ghosts, output):
    seeds = evaluation_seeds(
        exp.training.seed, exp.training.evaluation_episodes, "validation"
    )
    pairs = []
    eligible_runner, eligible_ghost = {}, {}
    if exp.training.progression == "strict":
        for candidate in runners:
            score, _ = runner_skills(exp, candidate, ("R1","R2","R3","R4","R5","R6"), seeds)
            eligible_runner[candidate["identity"]] = score[0] >= 1
        for candidate in ghosts:
            m = duration_panel(exp, ["scripted"], candidate, seeds)
            eligible_ghost[candidate["identity"]] = all(
                d["capture_rate"] >= exp.training.ghost_capture_threshold
                and d["field_capture_rate"] >= exp.training.ghost_field_capture_threshold
                for d in m["by_duration"].values())
    for runner in runners:
        for ghost in ghosts:
            mirror = duration_panel(
                exp, [runner, runner], ghost, seeds, device=exp.training.device
            )
            proxy = duration_panel(
                exp,
                [runner, "scripted"],
                ghost,
                seeds,
                device=exp.training.device,
            )
            pair_no = len(pairs) + 1
            if (
                pair_no == 1
                or pair_no % 5 == 0
                or pair_no == len(runners) * len(ghosts)
            ):
                print(
                    f"Validated pair {pair_no}/{len(runners) * len(ghosts)}", flush=True
                )
            pairs.append(
                dict(
                    runner=runner["identity"],
                    ghost=ghost["identity"],
                    runner_eligible=eligible_runner.get(runner["identity"]),
                    ghost_eligible=eligible_ghost.get(ghost["identity"]),
                    score=event_score(exp.training, mirror, proxy),
                    mirror=mirror,
                    proxy=proxy,
                )
            )
    deployable = [p for p in pairs if all(
        getattr(exp.controllers, role) == "scripted" or p[role+"_eligible"] is not False
        for role in ("runner","ghost"))]
    if not deployable:
        json_file(output, dict(pairs=pairs, seeds=seeds, selected=None))
        raise ValueError("No eligible pair for the configured runtime controllers. Evaluate a scripted fallback.")
    selected = max(deployable, key=lambda p: p["score"])
    runner = next(r for r in runners if r["identity"] == selected["runner"])
    ghost = next(g for g in ghosts if g["identity"] == selected["ghost"])
    checks = {
        "stationary_vs_ghost": (["stay"], ghost),
        "random_vs_scripted": (["random"], "scripted"),
        "scripted_vs_ghost": (["scripted"], ghost),
        "runner_vs_scripted": ([runner], "scripted"),
        "runner_vs_ghost": ([runner], ghost),
    }
    report = dict(
        selection_version=2,
        seeds=seeds,
        resolved=exp.resolved(),
        pairs=pairs,
        candidates={p["identity"]: p["source"] for p in [*runners, *ghosts]},
        selected={k: selected[k] for k in ("runner", "ghost", "score")},
        baselines={
            k: duration_panel(exp, rs, g, seeds, device=exp.training.device)
            for k, (rs, g) in checks.items()
        },
    )
    json_file(output, report)
    return runner, ghost, report


def verify_files(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if sha256(root / "config.json") != manifest["config_sha256"]:
        raise ValueError("Release configuration hash mismatch.")
    if (
        set(manifest["policies"]) != {"runner", "ghost"}
        or manifest["observation_version"] != OBSERVATION_VERSION
        or manifest["observation_size"] != OBSERVATION_SIZE
        or manifest["actions"] != ["MOVE_UP", "STAY", "MOVE_DOWN"]
    ):
        raise ValueError("Invalid release schema or role metadata.")
    config = json.loads(json.dumps(load(root / "config.json").resolved()))
    if manifest["environment"] != {
        k: config[k] for k in ("environment", "physics", "world", "rewards", "escape", "effects")
    }:
        raise ValueError("Release environment metadata mismatch.")
    for role, item in manifest["policies"].items():
        path = root / f"{role}.pt"
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Release {role} file hash mismatch.")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if (raw.get("observation_version") != OBSERVATION_VERSION or raw.get("observation_size") != OBSERVATION_SIZE
                or any(k in raw for k in ("replay", "optimizer", "target"))):
            raise ValueError(f"Release {role} must contain native current-schema inference weights.")
        data = snapshot(path, role)
        if (
            data["identity"] != item["identity"]
            or list(data["settings"]["hidden_layers"]) != item["hidden_layers"]
        ):
            raise ValueError(f"Release {role} metadata mismatch.")
    return manifest


def graphic_check(root):
    env = {
        **os.environ,
        "SDL_VIDEODRIVER": "dummy",
        "SDL_AUDIODRIVER": "dummy",
        "CUDA_VISIBLE_DEVICES": "",
    }
    measurements = []
    for mode in ("competitive", "solo", "spectator"):
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.main",
                "--play",
                "--verify-game",
                "--mode",
                mode,
                "--device",
                "cpu",
                "--runner-weights",
                str(root / "runner.pt"),
                "--ghost-weights",
                str(root / "ghost.pt"),
                "--config",
                str(root / "config.json"),
            ],
            env=env,
            check=True,
            timeout=60,
            capture_output=True,
        )
        measurements.append(json.loads(run.stdout.splitlines()[-1]))
    return measurements


def package(exp, runner, ghost, validation, destination, *, assessment_seed=None):
    assessment_seed = exp.training.seed if assessment_seed is None else assessment_seed
    if not 0 <= assessment_seed < 2**30:
        raise ValueError("Use an assessment seed in [0, 2**30).")
    dest = Path(destination)
    if dest.exists():
        manifest = verify_files(dest)
        resolved = json.loads(json.dumps(exp.resolved()))
        if (
            json.loads((dest / "config.json").read_text()) == resolved
            and all(
                manifest["policies"][role]["identity"] == data["identity"]
                for role, data in (("runner", runner), ("ghost", ghost))
            )
            and manifest.get("assessment_seed", exp.training.seed) == assessment_seed
            and (dest / "ghost-chase.zip").is_file()
        ):
            return manifest
        raise FileExistsError(
            f"Release already exists at {dest}. Choose a fresh --release-dir."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "release"
        root.mkdir()
        policies = {}
        for role, data in (("runner", runner), ("ghost", ghost)):
            p = root / f"{role}.pt"
            torch.save(
                {
                    **lightweight(data),
                    "provenance": data["provenance"],
                    "experiment": exp.resolved(),
                },
                p,
            )
            source_file = Path(data.get("source_checkpoint", data["source"]))
            policies[role] = dict(
                identity=digest(data),
                parameter_count=sum(t.numel() for t in data["online"].values()),
                source=data["source"],
                sha256=sha256(p),
                hidden_layers=list(data["settings"]["hidden_layers"]),
                provenance=data["provenance"],
                source_checkpoint=str(source_file),
                source_file_sha256=sha256(source_file)
                if source_file.is_file()
                else None,
            )
        json_file(root / "config.json", exp.resolved())
        # Reload the exact exported bytes before the independent final assessment.
        r, g = (snapshot(root / f"{role}.pt", role) for role in ("runner", "ghost"))
        seeds = evaluation_seeds(
            assessment_seed, exp.training.evaluation_episodes, "test"
        )
        held = {
            k: duration_panel(exp, rs, op, seeds)
            for k, rs, op in (
                ("mirror", [r, r], g),
                ("scripted_competitor", [r, "scripted"], g),
                ("runner_vs_scripted", [r], "scripted"),
                ("scripted_vs_ghost", ["scripted"], g),
                ("runner_vs_ghost", [r], g),
            )
        }
        runtime_runner = "scripted" if exp.controllers.runner == "scripted" else r
        runtime_ghost = "scripted" if exp.controllers.ghost == "scripted" else g
        held["event"] = duration_panel(exp, [runtime_runner, "scripted"], runtime_ghost, seeds)
        rendering = graphic_check(root)
        from src.training.release_checks import verify_outcomes

        outcomes = verify_outcomes(exp.config)
        selected = next(
            p
            for p in validation["pairs"]
            if all(p[k] == validation["selected"][k] for k in ("runner", "ghost"))
        )
        manifest = dict(
            format_version=2,
            observation_version=OBSERVATION_VERSION,
            observation_size=OBSERVATION_SIZE,
            escape_extension=dict(offset=ESCAPE_OFFSET, features=list(ESCAPE_FEATURES)),
            geometry_extension=dict(offset=ESCAPE_OFFSET+len(ESCAPE_FEATURES), size=49,
                sections=2, passages_per_section=3, passage_fields=["present","low_dy","high_dy","center_dy",
                "reach_margin","apple_present","apple_dy"], per_section_prefix="time_to_contact",
                tail=["door_low_dy","door_high_dy","door_center_dy","intercept_dy","target_dy"]),
            supported_durations=list(exp.config.game.available_durations),
            evaluation_durations=list(exp.training.durations) if exp.training.sample_durations else [exp.config.game.match_duration_seconds],
            actions=["MOVE_UP", "STAY", "MOVE_DOWN"],
            policies=policies,
            event_controllers=exp.resolved()["controllers"],
            environment={
                k: exp.resolved()[k]
                for k in ("environment", "physics", "world", "rewards", "escape", "effects")
            },
            config_sha256=sha256(root / "config.json"),
            validation=selected,
            held_out=held,
            assessment_seed=assessment_seed,
            validation_pair_count=len(validation["pairs"]),
            verification=dict(
                cpu_reload=True,
                graphical_modes=["competitive", "solo", "spectator"],
                graphical_driver="SDL dummy",
                rendering=rendering,
                outcomes=outcomes,
            ),
            limitations=[
                "Migration preserves previous decisions. Bounded verification does not establish learned escape skill.",
                "Human difficulty and physical input/display latency require manual playtesting.",
                "Budget progression does not certify mastery. Large physics edits change the policy distribution.",
            ],
        )
        json_file(root / "manifest.json", manifest)
        verify_files(root)
        summary = (
            f"Ghost Chase | {exp.config.difficulty.value} | {exp.config.game.match_duration_seconds}s\n"
            f"Competitor {exp.controllers.runner} | Ghost {exp.controllers.ghost} | scripted human proxy\n"
            f"Held-out competitive matches: {held['event']['episodes']}\n"
            f"Capture rate: {held['event']['capture_rate']:.1%}\n"
            f"Median duration: {held['event']['seconds_median']:.1f}s\n"
            "Human playtesting pending. See manifest.json for seeds, provenance and measurements.\n"
        )
        (root / "summary.txt").write_text(summary)
        with zipfile.ZipFile(
            root / "ghost-chase.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for file in sorted(root.iterdir()):
                if file.suffix != ".zip":
                    archive.write(file, f"models/release/{file.name}")
            for path in sorted(Path("src").rglob("*.py")):
                archive.write(path, path.as_posix())
            archive.write("configs/club-fair.toml")
            for asset in sorted(Path("assets").rglob("*")):
                if asset.is_file() and asset.name != ".gitkeep":
                    archive.write(asset)
            archive.writestr(
                "requirements-play.txt", "numpy==2.2.6\npygame==2.6.1\ntorch==2.8.0\n"
            )
            archive.writestr(
                "PLAY.txt",
                "Python 3.12. Install requirements-play.txt, then run python -m src.main --play.\n"
                f"Competitor: {exp.controllers.runner}. Ghost: {exp.controllers.ghost}. Use --scripted for both scripted.\n"
                "Choose difficulty with Left/Right, mode with Up/Down and duration with Tab.\n"
                "Survive until unlock, then enter the green gate. Steer vertically while waiting.\n"
                "Press Enter to start. Arrows/W/S move, P pauses, R restarts, Esc ends the match.\n",
            )
        root.rename(dest)
    return manifest
