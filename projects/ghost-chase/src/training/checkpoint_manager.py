"""Atomic episode-boundary snapshots with bounded history and independent policies."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.agents.dqn import atomic_save


class Checkpoints:
    def __init__(self, directory, retention):
        self.root = Path(directory)
        if type(retention) is not int or retention < 0:
            raise ValueError("Retention must be a non-negative integer.")
        self.retention = retention
        self.root.mkdir(exist_ok=True, parents=True)

    @staticmethod
    def read(path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("trainer_version") != 1 or data.get("agent", {}).get("replay") is None:
            raise ValueError("Expected a full resumable trainer checkpoint.")
        return data

    def _link(self, source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            path = Path(tmp) / "snapshot"
            os.link(source, path)
            os.replace(path, target)

    def save(self, data, *, archive=False, boundary=None):
        latest = self.root / "latest.pt"
        atomic_save(data, latest)
        if boundary:
            self._link(latest, self.root / "stages" / boundary / "boundary.pt")
        history = self.root / "checkpoints"
        if archive and self.retention:
            self._link(latest, history / f"{data['agent']['decisions']:012d}.pt")
        if history.exists():
            files = sorted(history.glob("[0-9]" * 12 + ".pt"), reverse=True)
            for old in files[self.retention :]:
                old.unlink()

    def policy(self, stage, payload):
        destination = self.root / "stages" / stage / "best.pt"
        atomic_save(payload, destination)
        if stage == "R5":
            self._link(destination, self.root / "best.pt")
