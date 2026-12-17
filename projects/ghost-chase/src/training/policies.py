"""Compatible, CPU-resident inference snapshots and fixed episode opponents."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path

import torch

from src.agents import FrozenPolicy
from src.environment import Action
from src.game_modes.controllers import ScriptedGhostController, ScriptedRunnerController


def read_agent(path, role=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("pipeline_version") == 1:
        if role not in data["champions"]:
            raise ValueError(f"No selected {role} at this checkpoint boundary.")
        return data["champions"][role]
    agent = data.get("agent", data)
    if agent is data:
        return agent
    return {**agent, **{k: data[k] for k in ("provenance", "experiment") if k in data}}


def match_policy(path, role, config, device="cpu"):
    """Check the published file digest when loading a named model from a release."""
    path = Path(path)
    manifest = path.parent / "manifest.json"
    if path.name == f"{role}.pt" and manifest.is_file():
        item = json.loads(manifest.read_text())["policies"][role]
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Release {role} file hash mismatch: {path}")
    return FrozenPolicy.from_checkpoint(path, role=role, config=config, device=device)


def lightweight(data):
    keys = (
        "checkpoint_version",
        "role",
        "observation_size",
        "observation_version",
        "action_size",
        "settings",
        "online",
    )
    return {k: data[k] for k in keys}


def digest(data):
    h = hashlib.sha256()
    for key, tensor in data["online"].items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def snapshot(path, role):
    return policy_snapshot(read_agent(path, role), path, role)


def policy_snapshot(data, path, role):
    """Normalize both file-backed policies and historical entries from a full run."""
    from src.agents.dqn import migrate_inputs
    origin = data
    data = migrate_inputs(data, role)
    FrozenPolicy.from_state(data, role=role)
    provenance = {"source": str(path), **data.get("provenance", {})}
    if origin is not data:
        provenance.update(original_identity=digest(origin), original_checkpoint=str(path), original_schema=origin["observation_version"])
    for key in ("seed", "decisions", "updates"):
        if key in origin:
            provenance[key] = origin[key]
    if "experiment" in origin and "training_experiment" not in provenance:
        provenance["training_experiment"] = origin["experiment"]
    return {
        **lightweight(data),
        "source": str(path),
        "identity": digest(data),
        "provenance": provenance,
    }


class Baseline:
    def __init__(self, name, role, config, seed, strength=1.0):
        choices = (
            ("scripted", "up", "down", "stay", "random", "pattern", "obstacle")
            if role == "runner"
            else ("scripted",)
        )
        if name not in choices:
            raise ValueError(f"Unknown {role} controller {name}.")
        self.name, self.rng, self.strength = name, random.Random(seed), strength
        self.controller = (
            ScriptedGhostController if role == "ghost" else ScriptedRunnerController
        )(config)
        self.hz = config.game.simulation_hz

    def select_action(self, observation):
        if self.name == "scripted":
            if self.strength < 1 and self.rng.random() >= self.strength:
                return Action.STAY
            return self.controller.select_action(observation)
        if self.name == "obstacle":
            return self.controller.select_action(replace(observation, apples=()))
        if self.name == "random":
            return Action(self.rng.randrange(3))
        if self.name == "pattern":
            return (Action.MOVE_UP, Action.STAY, Action.MOVE_DOWN, Action.STAY)[
                (observation.tick // self.hz) % 4
            ]
        return {"up": Action.MOVE_UP, "down": Action.MOVE_DOWN, "stay": Action.STAY}[
            self.name
        ]


def controller(spec, role, config, seed, *, strength=1.0, device="cpu"):
    if isinstance(spec, dict):
        return FrozenPolicy.from_state(spec, role=role, config=config, device=device)
    return Baseline(spec, role, config, seed, strength)


def candidates(directory, role):
    return [
        (str(path), snapshot(path, role))
        for path in sorted(Path(directory).rglob("*.pt"))
    ]
