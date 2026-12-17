"""Shared runtime utilities for Ghost Chase."""

from __future__ import annotations

import logging
import platform
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import numpy as np
    import torch


DevicePreference = Literal["auto", "cpu", "cuda"]

DEFAULT_SEED = 42
MAX_SEED = (2**32) - 1

LOGGER = logging.getLogger(__name__)


class DeviceUnavailableError(RuntimeError):
    """Raised when a requested compute device is unavailable."""


@dataclass(frozen=True, slots=True)
class RuntimeInfo:
    """Information about the current execution environment."""

    python_version: str
    platform: str
    torch_version: str
    device: str
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str | None
    gpu_memory_gib: float | None


def configure_logging(level: str = "INFO") -> None:
    """Configure application-wide logging."""

    numeric_level = getattr(logging, level.upper(), None)

    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level}")

    logging.basicConfig(
        level=numeric_level,
        format=(
            "%(asctime)s | "
            "%(levelname)-8s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%H:%M:%S",
    )


def resolve_device(
    preference: DevicePreference = "auto",
) -> torch.device:
    """Resolve the requested PyTorch compute device."""

    import torch

    if preference == "cpu":
        return torch.device("cpu")

    if preference == "cuda":
        if not torch.cuda.is_available():
            raise DeviceUnavailableError(
                "CUDA was explicitly requested, but it is unavailable. "
                "Check your NVIDIA driver and PyTorch installation, "
                "or use --device cpu."
            )

        return torch.device("cuda:0")

    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")

        return torch.device("cpu")

    raise ValueError(
        f"Unsupported device preference: {preference}"
    )


def validate_seed(seed: int) -> None:
    """Validate a seed shared by Python, NumPy and PyTorch."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("Seed must be an integer.")

    if not 0 <= seed <= MAX_SEED:
        raise ValueError(
            f"Seed must be between 0 and {MAX_SEED}."
        )


def seed_everything(
    seed: int,
    device: torch.device | None = None,
) -> np.random.Generator:
    """
    Initialize Python, NumPy and PyTorch random generators.

    Returns an independent NumPy generator that can be passed
    to simulation or training components.

    Seeding does not guarantee deterministic execution across
    different devices, platforms or library versions.
    """

    validate_seed(seed)

    import numpy as np
    import torch

    random.seed(seed)

    # Compatibility with libraries using NumPy's legacy global RNG.
    np.random.seed(seed)

    # Seed the CPU generator without requiring CUDA initialization.
    torch.random.default_generator.manual_seed(seed)

    if device is not None and device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    LOGGER.debug("Random generators initialized with seed %d", seed)

    return np.random.default_rng(seed)


def get_runtime_info(device: torch.device) -> RuntimeInfo:
    """Collect information about the current runtime."""

    import torch

    cuda_available = torch.cuda.is_available()

    gpu_name: str | None = None
    gpu_memory_gib: float | None = None

    # Only query GPU properties when CUDA is the selected device.
    if device.type == "cuda" and cuda_available:
        properties = torch.cuda.get_device_properties(device)

        gpu_name = properties.name
        gpu_memory_gib = properties.total_memory / (1024**3)

    return RuntimeInfo(
        python_version=platform.python_version(),
        platform=platform.system(),
        torch_version=str(torch.__version__),
        device=str(device),
        cuda_available=cuda_available,
        cuda_version=torch.version.cuda,
        gpu_name=gpu_name,
        gpu_memory_gib=gpu_memory_gib,
    )


def log_runtime_info(info: RuntimeInfo) -> None:
    """Display runtime information using the application logger."""

    LOGGER.info("Python version: %s", info.python_version)
    LOGGER.info("Platform: %s", info.platform)
    LOGGER.info("PyTorch version: %s", info.torch_version)
    LOGGER.info("Selected device: %s", info.device)
    LOGGER.info("CUDA available: %s", info.cuda_available)

    if info.cuda_version is not None:
        LOGGER.info("PyTorch CUDA version: %s", info.cuda_version)

    if info.gpu_name is not None:
        LOGGER.info("GPU: %s", info.gpu_name)

    if info.gpu_memory_gib is not None:
        LOGGER.info(
            "GPU memory: %.2f GiB",
            info.gpu_memory_gib,
        )
