"""Entry point:  python -m src.main"""
from __future__ import annotations

import argparse
import os
import sys


def smoke_test(frames: int = 10) -> int:
    """Headless check: open every scene, run some frames, leave it, repeat."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    from src.app import App

    app = App()
    for name in ("menu", "rps", "pong", "sound", "menu"):
        app.scenes.switch(name)
        for _ in range(frames):
            app.step(1 / 60)
        print(f"ok: scene '{app.scenes.current_name}' ran {frames} frames")
    app.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai-arcade", description="AI Arcade desktop app")
    parser.add_argument("--fullscreen", action="store_true", help="start in fullscreen")
    parser.add_argument("--smoke-test", action="store_true",
                        help="open every screen headlessly and exit (for CI / quick checks)")
    args = parser.parse_args(argv)
    if args.smoke_test:
        return smoke_test()
    from src.app import App

    App(fullscreen=args.fullscreen).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
