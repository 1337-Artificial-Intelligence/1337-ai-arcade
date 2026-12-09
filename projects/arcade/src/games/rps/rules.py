"""Pure Rock-Paper-Scissors rules (no pygame, easy to unit test)."""
from __future__ import annotations

import random
from enum import Enum


class Move(str, Enum):
    ROCK = "rock"
    PAPER = "paper"
    SCISSORS = "scissors"

    @property
    def label(self) -> str:
        return self.value.upper()


class Outcome(str, Enum):
    WIN = "win"    # the player wins
    LOSE = "lose"  # the computer wins
    DRAW = "draw"


_BEATS = {Move.ROCK: Move.SCISSORS, Move.SCISSORS: Move.PAPER, Move.PAPER: Move.ROCK}


def decide(player: Move, computer: Move) -> Outcome:
    """Standard rules: rock > scissors > paper > rock."""
    if player == computer:
        return Outcome.DRAW
    return Outcome.WIN if _BEATS[player] == computer else Outcome.LOSE


def random_move(rng: random.Random | None = None) -> Move:
    """Uniformly random computer move (this is a rule, not machine learning)."""
    return (rng or random).choice(list(Move))
