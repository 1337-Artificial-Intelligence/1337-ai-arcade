"""Synthetic hands for testing the gesture recognizer."""
from __future__ import annotations

import numpy as np

# direction (angle from "up") of each finger base, x offset of knuckles
_KNUCKLE_X = {"index": -30, "middle": -10, "ring": 10, "pinky": 30}
_ORDER = ["index", "middle", "ring", "pinky"]


def make_hand(extended: dict[str, bool], rotation: float = 0.0, scale: float = 1.0,
              offset=(0.0, 0.0)) -> np.ndarray:
    """21x2 landmarks. Wrist at origin, fingers point to -y (up in image coordinates)."""
    pts = np.zeros((21, 2))
    pts[0] = (0, 0)
    for i, (dx, dy) in enumerate([(-25, -20), (-35, -40), (-45, -60), (-55, -75)], start=1):
        pts[i] = (dx, dy)  # thumb, always the same
    for f_i, name in enumerate(_ORDER):
        base = 5 + 4 * f_i
        x = _KNUCKLE_X[name]
        pts[base] = (x, -90)                       # MCP
        if extended[name]:
            pts[base + 1] = (x, -130)
            pts[base + 2] = (x, -160)
            pts[base + 3] = (x, -185)              # tip far from wrist
        else:
            pts[base + 1] = (x, -125)
            pts[base + 2] = (x + 2, -100)
            pts[base + 3] = (x + 3, -70)           # tip folded back toward the palm
    c, s = np.cos(rotation), np.sin(rotation)
    pts = pts @ np.array([[c, -s], [s, c]]).T
    return pts * scale + np.array(offset)


ROCK = dict(index=False, middle=False, ring=False, pinky=False)
PAPER = dict(index=True, middle=True, ring=True, pinky=True)
SCISSORS = dict(index=True, middle=True, ring=False, pinky=False)
POINTING = dict(index=True, middle=False, ring=False, pinky=False)
