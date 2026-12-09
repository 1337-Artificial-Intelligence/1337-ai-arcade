"""Download the MediaPipe hand model (only needed with mediapipe >= 0.10.22)."""
from __future__ import annotations

import sys
import urllib.request

from src import config as C


def main() -> int:
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {C.HAND_MODEL_URL}")
    try:
        urllib.request.urlretrieve(C.HAND_MODEL_URL, C.HAND_MODEL_PATH)
    except Exception as exc:
        print(f"Download failed: {exc}")
        return 1
    print(f"Saved to {C.HAND_MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
