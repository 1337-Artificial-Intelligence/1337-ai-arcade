"""Ghost Chase application entry point."""

from __future__ import annotations

import argparse
import logging

from collections.abc import Sequence

from src import __version__

from src.config import Difficulty

from src.runtime import (
    DEFAULT_SEED,
    DeviceUnavailableError,
    configure_logging,
    get_runtime_info,
    log_runtime_info,
    resolve_device,
    seed_everything,
    validate_seed,
)


LOGGER = logging.getLogger(__name__)


def parse_seed(value: str) -> int:
    """Convert and validate a command-line seed."""

    try:
        seed = int(value)

        validate_seed(seed)

    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            str(exc)
        ) from exc

    return seed


def build_parser() -> argparse.ArgumentParser:
    """Create the application argument parser."""

    parser = argparse.ArgumentParser(
        prog="ghost-chase",
        description=(
            "Ghost Chase — a competitive survival game "
            "combining multi-agent reinforcement learning "
            "and computer vision."
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"Ghost Chase {__version__}",
    )

    parser.add_argument(
        "--play",
        action="store_true",
        help="Launch the graphical gameplay application.",
    )

    parser.add_argument(
        "--difficulty",
        choices=tuple(
            difficulty.value
            for difficulty in Difficulty
        ),
        default=None,
        help="Override the experiment difficulty.",
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help=(
            "Compute device used by AI agents. "
            "Default: auto."
        ),
    )

    parser.add_argument(
        "--seed",
        type=parse_seed,
        default=DEFAULT_SEED,
        help=f"Random seed. Default: {DEFAULT_SEED}.",
    )

    parser.add_argument(
        "--log-level",
        choices=(
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        ),
        type=str.upper,
        default="INFO",
        help="Application logging verbosity. Default: INFO.",
    )

    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--mode", choices=("competitive", "solo", "spectator"), default="competitive"
    )
    parser.add_argument("--duration", type=int)
    parser.add_argument("--set", action="append", default=[], metavar="GROUP.FIELD=VALUE")
    for role in ("runner", "ghost"):
        parser.add_argument(f"--{role}-controller", choices=("learned", "scripted"))
    from pathlib import Path
    bundle = Path("models/event-m152")
    if not (bundle / "manifest.json").is_file():
        bundle = Path("models/release")
    parser.add_argument("--runner-weights", default=str(bundle / "runner.pt"))
    parser.add_argument("--ghost-weights", default=str(bundle / "ghost.pt"))
    parser.add_argument(
        "--scripted", action="store_true", help="Use labeled scripted demo opponents."
    )
    parser.add_argument(
        "--playtest-log", help="Append human match outcomes to this local JSONL file."
    )
    parser.add_argument(
        "--verify-game",
        action="store_true",
        help="Render a menu and a short match, then exit.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
) -> int:
    """Initialize or launch the Ghost Chase application."""

    parser = build_parser()

    args = parser.parse_args(argv)

    configure_logging(args.log_level)

    LOGGER.info(
        "Initializing Ghost Chase v%s",
        __version__,
    )

    try:
        device = resolve_device("cpu" if args.play and args.device == "auto" else args.device)

        seed_everything(
            seed=args.seed,
            device=device,
        )

        runtime_info = get_runtime_info(device)

    except DeviceUnavailableError as exc:
        LOGGER.error("%s", exc)
        return 1

    except ImportError as exc:
        LOGGER.error(
            "Required dependency unavailable: %s",
            exc,
        )

        LOGGER.error(
            "Install dependencies using: "
            "python -m pip install -r requirements.txt"
        )

        return 1

    except (RuntimeError, OSError) as exc:
        LOGGER.error(
            "Runtime initialization failed: %s",
            exc,
        )

        return 1

    log_runtime_info(runtime_info)

    LOGGER.info(
        "Random seed: %d",
        args.seed,
    )

    LOGGER.info(
        "Initialization completed successfully."
    )

    if not args.play:
        LOGGER.info(
            "Use --play to launch graphical gameplay."
        )

        return 0

    try:
        # Import the graphical application only when
        # interactive execution is explicitly requested.
        from src.game_modes.human_playing import run_game

        LOGGER.info(
            "Launching Ghost Chase gameplay."
        )

        from pathlib import Path
        import torch
        if device.type == "cpu":
            torch.set_num_threads(1)
        packaged = Path(args.ghost_weights).parent / "config.json"
        profile = args.config or (packaged if packaged.is_file() else "configs/club-fair.toml")
        return run_game(
            difficulty=args.difficulty, seed=args.seed, mode=args.mode, profile=profile,
            duration=args.duration, settings=args.set, runner_weights=args.runner_weights, ghost_weights=args.ghost_weights,
            runner_controller=args.runner_controller, ghost_controller=args.ghost_controller,
            scripted=args.scripted, device=device, verify=args.verify_game, playtest_log=args.playtest_log,
        )

    except (ImportError, RuntimeError, OSError, ValueError, KeyError) as exc:
        LOGGER.error(
            "Unable to launch graphical gameplay: %s",
            exc,
        )

        return 1

    except KeyboardInterrupt:
        LOGGER.info("Application interrupted.")

        return 130


if __name__ == "__main__":
    raise SystemExit(main())
