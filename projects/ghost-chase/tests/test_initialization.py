"""Tests for application and runtime initialization."""

from __future__ import annotations

import importlib
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.main import build_parser, main
from src.runtime import (
    DEFAULT_SEED,
    MAX_SEED,
    DeviceUnavailableError,
    get_runtime_info,
    resolve_device,
    seed_everything,
    validate_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestArgumentParser:

    def test_default_arguments(self) -> None:
        args = build_parser().parse_args([])

        assert args.device == "auto"
        assert args.seed == DEFAULT_SEED
        assert args.log_level == "INFO"

    @pytest.mark.parametrize("device", ["auto", "cpu", "cuda"])
    def test_valid_devices(self, device: str) -> None:
        args = build_parser().parse_args(
            ["--device", device]
        )

        assert args.device == device

    def test_custom_seed(self) -> None:
        args = build_parser().parse_args(
            ["--seed", "1337"]
        )

        assert args.seed == 1337

    def test_log_level_is_case_insensitive(self) -> None:
        args = build_parser().parse_args(
            ["--log-level", "debug"]
        )

        assert args.log_level == "DEBUG"

    @pytest.mark.parametrize(
        "arguments",
        [
            ["--device", "invalid"],
            ["--seed", "-1"],
            ["--seed", str(MAX_SEED + 1)],
            ["--seed", "invalid"],
            ["--log-level", "invalid"],
        ],
    )
    def test_invalid_arguments(
        self,
        arguments: list[str],
    ) -> None:
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(arguments)

        assert exc.value.code == 2

    def test_help(self, capsys: pytest.CaptureFixture) -> None:
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["--help"])

        assert exc.value.code == 0

        output = capsys.readouterr().out

        assert "--device" in output
        assert "--seed" in output
        assert "--log-level" in output


class TestDeviceSelection:

    def test_cpu_device(self) -> None:
        device = resolve_device("cpu")

        assert device.type == "cpu"

    def test_auto_selects_cpu_when_cuda_unavailable(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            torch.cuda,
            "is_available",
            lambda: False,
        )

        assert resolve_device("auto").type == "cpu"

    def test_auto_selects_cuda_when_available(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            torch.cuda,
            "is_available",
            lambda: True,
        )

        device = resolve_device("auto")

        assert device.type == "cuda"
        assert device.index == 0

    def test_explicit_cuda_when_unavailable(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            torch.cuda,
            "is_available",
            lambda: False,
        )

        with pytest.raises(DeviceUnavailableError):
            resolve_device("cuda")

    def test_explicit_cuda_when_available(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            torch.cuda,
            "is_available",
            lambda: True,
        )

        assert resolve_device("cuda").type == "cuda"

    def test_invalid_device(self) -> None:
        with pytest.raises(ValueError):
            resolve_device("invalid")

    def test_cpu_runtime_information(self) -> None:
        info = get_runtime_info(torch.device("cpu"))

        assert info.device == "cpu"
        assert info.python_version
        assert info.torch_version
        assert isinstance(info.cuda_available, bool)

        assert info.gpu_name is None
        assert info.gpu_memory_gib is None


class TestRandomSeed:

    @pytest.mark.parametrize(
        "seed",
        [0, DEFAULT_SEED, 1337, MAX_SEED],
    )
    def test_valid_seeds(self, seed: int) -> None:
        validate_seed(seed)

    @pytest.mark.parametrize(
        "seed",
        [-1, MAX_SEED + 1],
    )
    def test_invalid_seed_range(self, seed: int) -> None:
        with pytest.raises(ValueError):
            validate_seed(seed)

    @pytest.mark.parametrize(
        "seed",
        [True, False, "42", 42.5, None],
    )
    def test_invalid_seed_type(self, seed) -> None:
        with pytest.raises(TypeError):
            validate_seed(seed)

    def test_python_reproducibility(self) -> None:
        seed_everything(42)

        first = [
            random.random()
            for _ in range(10)
        ]

        seed_everything(42)

        second = [
            random.random()
            for _ in range(10)
        ]

        assert first == second

    def test_numpy_reproducibility(self) -> None:
        rng1 = seed_everything(42)
        first = rng1.random(10)

        rng2 = seed_everything(42)
        second = rng2.random(10)

        np.testing.assert_array_equal(first, second)

    def test_numpy_global_reproducibility(self) -> None:
        seed_everything(42)
        first = np.random.random(10)

        seed_everything(42)
        second = np.random.random(10)

        np.testing.assert_array_equal(first, second)

    def test_torch_reproducibility(self) -> None:
        device = torch.device("cpu")

        seed_everything(42, device)
        first = torch.rand(10, device=device)

        seed_everything(42, device)
        second = torch.rand(10, device=device)

        assert torch.equal(first, second)

    def test_different_seeds_produce_different_values(
        self,
    ) -> None:
        rng1 = seed_everything(42)
        rng2 = seed_everything(1337)

        assert not np.array_equal(
            rng1.random(10),
            rng2.random(10),
        )


class TestDependencies:

    @pytest.mark.parametrize(
        "module",
        [
            "pygame",
            "numpy",
            "torch",
            "gymnasium",
            "pettingzoo",
            "cv2",
            "mediapipe",
            "tensorboard",
            "tqdm",
            "pytest",
        ],
    )
    def test_required_dependency_import(
        self,
        module: str,
    ) -> None:
        assert importlib.import_module(module) is not None


class TestApplicationInitialization:

    def test_main_cpu(self) -> None:
        assert main(
            ["--device", "cpu", "--seed", "42"]
        ) == 0

    def test_main_auto_cpu_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            torch.cuda,
            "is_available",
            lambda: False,
        )

        assert main(["--device", "auto"]) == 0

    def test_main_cuda_unavailable(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(
            torch.cuda,
            "is_available",
            lambda: False,
        )

        assert main(["--device", "cuda"]) == 1
        assert "CUDA was explicitly requested" in caplog.text

    def test_module_entry_point(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.main",
                "--device",
                "cpu",
                "--seed",
                "42",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )

        assert result.returncode == 0, result.stderr
        assert (
            "Initialization completed successfully."
            in result.stderr
        )
    def test_imports_without_hardware_or_heavy_dependencies(
        self,
    ) -> None:
        script = """
import importlib
import importlib.abc
import pkgutil
import sys


BLOCKED = {
    "pygame",
    "cv2",
    "mediapipe",
    "torch",
    "numpy",
    "gymnasium",
    "pettingzoo",
}


class BlockHardwareImports(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise AssertionError(
                f"Unexpected import-time dependency: {fullname}"
            )

        return None


sys.meta_path.insert(0, BlockHardwareImports())

import src

# Phase 1: Verify that the core simulation remains
# independent of external dependencies.
CORE_MODULES = (
    "src.config",
    "src.environment",
    "src.environment.entities",
    "src.environment.physics",
    "src.environment.obstacle_generator",
    "src.environment.environment",
    "src.environment.observations",
    "src.environment.rewards",
)

for module_name in CORE_MODULES:
    importlib.import_module(module_name)

# Phase 2: Allow numerical, reinforcement learning,
# and neural network dependencies required by M07 and M08.
BLOCKED.difference_update({
    "numpy",
    "gymnasium",
    "pettingzoo",
    "torch",
})

# Verify that all project modules can be imported without
# loading graphical or computer vision libraries.
for module in pkgutil.walk_packages(
    src.__path__,
    prefix="src.",
):
    importlib.import_module(module.name)

# PyTorch imports are allowed, but importing project
# modules must not initialize CUDA.
import torch

assert not torch.cuda.is_initialized(), (
    "CUDA initialized during imports"
)

print("Import safety verified.")
"""

        environment = os.environ.copy()

        environment.pop("DISPLAY", None)
        environment.pop("WAYLAND_DISPLAY", None)
        environment["CUDA_VISIBLE_DEVICES"] = ""

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

        assert result.returncode == 0, result.stderr
        assert "Import safety verified." in result.stdout