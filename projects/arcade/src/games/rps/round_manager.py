"""Round logic for RPS: countdown, stable capture, score. No pygame, fully testable."""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from src import config as C
from src.games.rps.gesture_recognizer import GesturePrediction
from src.games.rps.rules import Move, Outcome, decide, random_move


class Phase(Enum):
    READY = "ready"
    COUNTDOWN = "countdown"
    RESULT = "result"


@dataclass
class Score:
    player: int = 0
    computer: int = 0
    draws: int = 0

    @property
    def rounds(self) -> int:
        return self.player + self.computer + self.draws


@dataclass(frozen=True)
class RoundResult:
    player: Move
    computer: Move
    outcome: Outcome
    confidence: float


class RoundManager:
    DEFAULT_READY = "Show one hand to the camera, then press SPACE."

    def __init__(self, countdown: float = C.RPS_COUNTDOWN_SECONDS,
                 capture_window: float = C.RPS_CAPTURE_WINDOW,
                 min_samples: int = C.RPS_MIN_SAMPLES,
                 min_agreement: float = C.RPS_MIN_AGREEMENT,
                 min_confidence: float = C.RPS_MIN_CONFIDENCE,
                 rng: random.Random | None = None) -> None:
        self.countdown = countdown
        self.capture_window = capture_window
        self.min_samples = min_samples
        self.min_agreement = min_agreement
        self.min_confidence = min_confidence
        self.rng = rng or random.Random()
        self.phase = Phase.READY
        self.score = Score()
        self.result: RoundResult | None = None
        self.message = self.DEFAULT_READY
        self._elapsed = 0.0
        self._samples: list[GesturePrediction | None] = []

    # ------------------------------------------------------------------ flow
    @property
    def remaining(self) -> float:
        return max(0.0, self.countdown - self._elapsed)

    def start_round(self, hand_visible: bool = True) -> bool:
        if self.phase == Phase.COUNTDOWN:
            return False
        if not hand_visible:
            self.message = "No hand detected. Put one hand in view first."
            return False
        self.phase = Phase.COUNTDOWN
        self.result = None
        self._elapsed = 0.0
        self._samples = []
        self.message = "Get ready... show your gesture on SHOOT!"
        return True

    def feed(self, prediction: GesturePrediction | None) -> None:
        """Give the manager one new camera-frame prediction (None = no hand)."""
        if self.phase == Phase.COUNTDOWN and self._elapsed >= self.countdown - self.capture_window:
            self._samples.append(prediction)

    def update(self, dt: float) -> RoundResult | None:
        if self.phase != Phase.COUNTDOWN:
            return None
        self._elapsed += dt
        if self._elapsed >= self.countdown:
            return self._finish_capture()
        return None

    def play_manual(self, move: Move) -> RoundResult:
        """Demo / keyboard fallback: play a round with a move chosen by key."""
        return self._conclude(move, 1.0)

    def next_round(self) -> None:
        self.phase = Phase.READY
        self.result = None
        self.message = self.DEFAULT_READY

    def reset_score(self) -> None:
        self.score = Score()
        self.next_round()
        self.message = "Score reset."

    # --------------------------------------------------------------- internals
    def _finish_capture(self) -> RoundResult | None:
        samples, self._samples = self._samples, []
        with_hand = [s for s in samples if s is not None]
        if len(samples) < self.min_samples or not with_hand:
            return self._fail("No hand detected. Keep one hand in view and try again.")
        moves = Counter(s.move for s in with_hand if s.move is not None)
        if not moves:
            return self._fail("Not sure what that gesture was. Try again.")
        move, count = moves.most_common(1)[0]
        confidences = [s.confidence for s in with_hand if s.move == move]
        mean_conf = sum(confidences) / len(confidences)
        if count < self.min_samples or count / len(samples) < self.min_agreement \
                or mean_conf < self.min_confidence:
            return self._fail("Not sure what that gesture was. Hold it steady and try again.")
        return self._conclude(move, mean_conf)

    def _fail(self, message: str) -> None:
        self.phase = Phase.READY
        self.message = message
        return None

    def _conclude(self, player: Move, confidence: float) -> RoundResult:
        computer = random_move(self.rng)  # picked only after the player's move is locked
        outcome = decide(player, computer)
        if outcome == Outcome.WIN:
            self.score.player += 1
        elif outcome == Outcome.LOSE:
            self.score.computer += 1
        else:
            self.score.draws += 1
        self.result = RoundResult(player, computer, outcome, confidence)
        self.phase = Phase.RESULT  # score is only touched here, once per round
        self.message = {Outcome.WIN: "You win this round!",
                        Outcome.LOSE: "The computer wins this round.",
                        Outcome.DRAW: "It's a draw."}[outcome]
        return self.result

    @property
    def countdown_label(self) -> str:
        remaining = self.remaining
        return "SHOOT!" if remaining <= 0.35 else str(math.ceil(remaining - 0.35))
