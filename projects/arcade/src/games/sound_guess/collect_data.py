"""Interactive tool to record your own animal imitations for the dataset.

    python -m src.games.sound_guess.collect_data --speaker youssef --count 10
    python -m src.games.sound_guess.collect_data --speaker sara --labels cat dog --count 8
"""
from __future__ import annotations

import argparse
import time

from src import config as C
from src.games.sound_guess.audio_features import check_quality
from src.games.sound_guess.recorder import check_microphone, record_clip
from src.utils.audio_io import write_wav


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record animal imitations for AI Arcade")
    parser.add_argument("--speaker", required=True, help="your name (no underscores), e.g. youssef")
    parser.add_argument("--labels", nargs="+", default=list(C.ANIMALS))
    parser.add_argument("--count", type=int, default=10, help="clips per animal")
    args = parser.parse_args(argv)
    speaker = args.speaker.replace("_", "-").lower()

    ok, info = check_microphone()
    if not ok:
        print(info)
        return 1
    print(f"Using microphone: {info}")
    print(f"Each clip is {C.AUDIO_DURATION:.0f} s. Vary your imitations (pitch, length, style).")
    for label in args.labels:
        out_dir = C.SOUND_DATASET_DIR / label
        saved = 0
        while saved < args.count:
            try:
                answer = input(f"[{label}] clip {saved + 1}/{args.count} - press Enter to record "
                               "(s = skip animal, q = quit): ").strip().lower()
            except EOFError:
                return 0
            if answer == "q":
                return 0
            if answer == "s":
                break
            print("  recording... imitate a", label)
            samples = record_clip()
            quality = check_quality(samples)
            if not quality.ok:
                print("  rejected:", quality.problem)
                continue
            path = out_dir / f"{speaker}_{int(time.time() * 1000)}.wav"
            write_wav(path, samples, C.AUDIO_SAMPLE_RATE)
            saved += 1
            print(f"  saved {path.name}")
    print("Done. Now run: make train-audio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
