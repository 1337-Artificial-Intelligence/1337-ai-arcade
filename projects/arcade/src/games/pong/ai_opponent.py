"""Predictive Pong AI: a plain algorithm (no neural network, no machine learning).

How it works
------------
1. Read the ball's position and velocity from the game state.
2. If the ball is travelling toward the AI paddle, compute *when* it will reach
   the paddle's x position:   t = (paddle_x - ball_x) / ball_vx
3. Compute the ball's y at that time:  y = ball_y + ball_vy * t.  The ball bounces
   off the top and bottom walls, so we "unfold" the bounces: the path is mapped
   onto a triangle wave that folds y back into the playable height.
4. Aim the paddle at that y.  Difficulty decides *how well*: a slower paddle
   (max_speed), a delay between decisions (reaction_time) and random aim error
   (error_px).  The paddle always moves at a limited speed - it never teleports.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.games.pong.entities import PongWorld


def predict_intercept_y(ball_x: float, ball_y: float, vx: float, vy: float,
                        target_x: float, top: float, bottom: float,
                        radius: float = 0.0) -> float | None:
    """Y coordinate of the ball centre when it reaches ``target_x`` (None if it moves away)."""
    if vx == 0:
        return None
    t = (target_x - ball_x) / vx
    if t < 0:
        return None
    lo, hi = top + radius, bottom - radius
    span = hi - lo
    if span <= 0:
        return (top + bottom) / 2
    unfolded = ball_y + vy * t - lo
    folded = unfolded % (2 * span)          # Python's % is always >= 0
    if folded > span:
        folded = 2 * span - folded
    return lo + folded


@dataclass(frozen=True)
class Difficulty:
    name: str
    max_speed: float      # px/s the AI paddle may move
    reaction_time: float  # seconds between re-planning decisions
    error_px: float       # standard deviation of the aiming error
    dead_zone: float = 6.0
    gain: float = 7.0     # proportional control (smooth movement, no jitter)


DIFFICULTIES = {
    "easy": Difficulty("Easy", max_speed=330.0, reaction_time=0.45, error_px=75.0),
    "normal": Difficulty("Normal", max_speed=470.0, reaction_time=0.25, error_px=35.0),
    "hard": Difficulty("Hard", max_speed=610.0, reaction_time=0.10, error_px=12.0),
}


class PongAI:
    def __init__(self, difficulty: Difficulty, rng: random.Random | None = None) -> None:
        self.difficulty = difficulty
        self.rng = rng or random.Random()
        self.target_y: float | None = None
        self._timer = 0.0

    def update(self, dt: float, world: PongWorld) -> float:
        """Return the paddle velocity (px/s) for this frame."""
        paddle = world.right
        if self.target_y is None:
            self.target_y = paddle.y
        self._timer -= dt
        if self._timer <= 0:
            self._timer = self.difficulty.reaction_time
            self.target_y = self._plan(world)
        diff = self.target_y - paddle.y
        if abs(diff) <= self.difficulty.dead_zone:
            return 0.0
        speed = self.difficulty.max_speed
        return max(-speed, min(speed, diff * self.difficulty.gain))

    def _plan(self, world: PongWorld) -> float:
        ball, paddle = world.ball, world.right
        if ball.vx > 0 and world.serve_timer <= 0:
            y = predict_intercept_y(ball.x, ball.y, ball.vx, ball.vy,
                                    paddle.x - paddle.width / 2 - ball.radius,
                                    0.0, world.height, ball.radius)
            if y is not None:
                return y + self.rng.gauss(0.0, self.difficulty.error_px)
        return world.height / 2  # ball is going away: drift back to the centre
