"""Train the audio classifier:  python -m src.games.sound_guess.train [--algorithm rf|svm]"""
from __future__ import annotations

import argparse

from src import config as C
from src.games.sound_guess.sound_classifier import TrainingDataError, train_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the animal-sound classifier")
    parser.add_argument("--algorithm", choices=["rf", "svm"], default="rf")
    parser.add_argument("--dataset", default=str(C.SOUND_DATASET_DIR))
    args = parser.parse_args(argv)
    try:
        report = train_model(dataset_dir=args.dataset, algorithm=args.algorithm)
    except TrainingDataError as exc:
        print(f"Cannot train: {exc}")
        return 1
    print(report.format())
    print(f"\nModel saved to {C.SOUND_MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
