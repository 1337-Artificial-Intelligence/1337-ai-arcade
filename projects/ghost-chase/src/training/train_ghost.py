"""Standalone ghost training entry point."""

import sys
from .pipeline import main

if __name__ == "__main__":
    raise SystemExit(main([*sys.argv[1:], "--phase", "ghost"]))
