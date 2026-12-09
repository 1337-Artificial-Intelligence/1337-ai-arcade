"""Gesture classification from MediaPipe hand landmarks (transparent, rule-based).

MediaPipe only gives us 21 landmark points. Turning them into Rock / Paper /
Scissors is done here with simple geometry:

* For each of the four fingers we compute  ratio = |tip - wrist| / |knuckle - wrist|.
  A straight finger has its tip far from the wrist (ratio ~1.7-2.0); a curled
  finger folds the tip back toward the palm (ratio ~0.6-1.1).
* Ratios are divided by a distance on the *same hand*, so the result does not
  depend on where the hand is in the frame, how big it is, or how it is rotated.
* Pattern of extended fingers -> gesture:
      none extended           -> ROCK
      all four extended       -> PAPER
      index + middle only     -> SCISSORS
      anything else           -> ambiguous (no guess is made)
* Confidence is how far every finger is from the extended/curled threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.games.rps.rules import Move

WRIST = 0
# (knuckle/MCP index, tip index) for index, middle, ring, pinky
FINGERS = {"index": (5, 8), "middle": (9, 12), "ring": (13, 16), "pinky": (17, 20)}
EXTENDED_RATIO = 1.35   # ratio above this => finger is extended
RATIO_SCALE = 0.35      # distance from the threshold that counts as "certain"
MIN_CONFIDENCE = 0.40


@dataclass(frozen=True)
class GesturePrediction:
    move: Move | None
    confidence: float
    extended: tuple[bool, ...]
    reason: str


def finger_ratios(landmarks: np.ndarray) -> list[float]:
    pts = np.asarray(landmarks, dtype=float)[:, :2]
    wrist = pts[WRIST]
    ratios = []
    for mcp, tip in FINGERS.values():
        base = np.linalg.norm(pts[mcp] - wrist)
        ratios.append(float(np.linalg.norm(pts[tip] - wrist) / base) if base > 1e-6 else 0.0)
    return ratios


def classify_landmarks(landmarks: np.ndarray | None) -> GesturePrediction:
    """Classify one hand (21 x 2 or 21 x 3 array in any consistent unit)."""
    if landmarks is None:
        return GesturePrediction(None, 0.0, (), "no hand")
    pts = np.asarray(landmarks, dtype=float)
    if pts.ndim != 2 or pts.shape[0] != 21 or pts.shape[1] < 2:
        return GesturePrediction(None, 0.0, (), "invalid landmarks")
    ratios = finger_ratios(pts)
    extended = tuple(r > EXTENDED_RATIO for r in ratios)
    certainty = [min(1.0, abs(r - EXTENDED_RATIO) / RATIO_SCALE) for r in ratios]
    confidence = float(np.mean(certainty))

    move: Move | None
    if extended == (False, False, False, False):
        move = Move.ROCK
    elif extended == (True, True, True, True):
        move = Move.PAPER
    elif extended == (True, True, False, False):
        move = Move.SCISSORS
    else:
        return GesturePrediction(None, confidence, extended, "ambiguous finger pattern")
    if confidence < MIN_CONFIDENCE:
        return GesturePrediction(None, confidence, extended, "low confidence")
    return GesturePrediction(move, confidence, extended, "ok")
