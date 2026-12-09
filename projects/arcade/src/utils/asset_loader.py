"""Asset helpers. Every path is resolved relative to the project directory."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pygame

from src.config import ASSETS_DIR


def asset_path(*parts: str) -> Path:
    """Return an absolute path inside the ``assets`` directory."""
    return ASSETS_DIR.joinpath(*parts)


@lru_cache(maxsize=64)
def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    """Load a font. A .ttf/.otf dropped into assets/fonts wins, otherwise a system font."""
    fonts_dir = asset_path("fonts")
    if fonts_dir.is_dir():
        candidates = sorted(fonts_dir.glob("*.ttf")) + sorted(fonts_dir.glob("*.otf"))
        for candidate in candidates:
            try:
                return pygame.font.Font(str(candidate), size)
            except (pygame.error, OSError):
                continue
    return pygame.font.SysFont("dejavusans,liberationsans,arial,helvetica", size, bold=bold)


def load_image_optional(*parts: str) -> pygame.Surface | None:
    """Load an image from assets/, or return None when it does not exist."""
    path = asset_path(*parts)
    if not path.is_file():
        return None
    try:
        return pygame.image.load(str(path))
    except (pygame.error, OSError):
        return None
