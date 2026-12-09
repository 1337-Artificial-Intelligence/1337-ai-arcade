"""Pong game state and physics. No pygame here, so it is easy to unit test."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from src import config as C


@dataclass
class Paddle:
    x: float                 # centre x
    y: float                 # centre y
    width: float = 16.0
    height: float = 110.0

    @property
    def top(self) -> float:
        return self.y - self.height / 2

    @property
    def bottom(self) -> float:
        return self.y + self.height / 2


@dataclass
class Ball:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 10.0

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass
class PongWorld:
    width: float = C.PONG_ARENA[0]
    height: float = C.PONG_ARENA[1]
    win_score: int = C.PONG_WIN_SCORE
    serve_delay: float = 0.9
    rng: random.Random = field(default_factory=random.Random)

    def __post_init__(self) -> None:
        margin = 40.0
        self.left = Paddle(margin, self.height / 2)
        self.right = Paddle(self.width - margin, self.height / 2)
        self.ball = Ball(self.width / 2, self.height / 2)
        self.score_left = 0
        self.score_right = 0
        self.winner: str | None = None
        self.serve_timer = 0.0
        self.reset_ball(self.rng.choice((-1, 1)))

    # ------------------------------------------------------------------ setup
    def reset_match(self) -> None:
        self.score_left = self.score_right = 0
        self.winner = None
        self.left.y = self.right.y = self.height / 2
        self.reset_ball(self.rng.choice((-1, 1)))

    def reset_ball(self, direction: int) -> None:
        """Put the ball in the centre and serve it toward ``direction`` (-1 left, +1 right)."""
        angle = self.rng.uniform(-0.35, 0.35)
        b = self.ball
        b.x, b.y = self.width / 2, self.height / 2
        speed = C.PONG_BALL_START_SPEED
        b.vx = direction * speed * math.cos(angle)
        b.vy = speed * math.sin(angle)
        self.serve_timer = self.serve_delay

    # ----------------------------------------------------------------- update
    def update(self, dt: float, left_velocity: float, right_velocity: float) -> list[str]:
        """Advance the simulation by ``dt`` seconds. Velocities are in px/s.
        Returns events: 'paddle', 'wall', 'score_left', 'score_right', 'win'."""
        events: list[str] = []
        if self.winner or dt <= 0:
            return events
        self._move_paddle(self.left, left_velocity, dt)
        self._move_paddle(self.right, right_velocity, dt)
        if self.serve_timer > 0:
            self.serve_timer = max(0.0, self.serve_timer - dt)
            return events
        # Sub-steps keep the ball from tunnelling through a paddle at low frame rates
        # and make results (almost) independent of the frame rate.
        steps = max(1, math.ceil(self.ball.speed * dt / (self.ball.radius * 0.5)))
        sub_dt = dt / steps
        for _ in range(steps):
            events += self._step_ball(sub_dt)
            if self.serve_timer > 0 or self.winner:
                break
        return events

    def _move_paddle(self, paddle: Paddle, velocity: float, dt: float) -> None:
        half = paddle.height / 2
        paddle.y = min(self.height - half, max(half, paddle.y + velocity * dt))

    def _step_ball(self, dt: float) -> list[str]:
        events: list[str] = []
        b = self.ball
        b.x += b.vx * dt
        b.y += b.vy * dt

        # Top / bottom walls: mirror the position back inside and reverse vy.
        if b.y - b.radius < 0:
            b.y = 2 * b.radius - b.y
            b.vy = abs(b.vy)
            events.append("wall")
        elif b.y + b.radius > self.height:
            b.y = 2 * (self.height - b.radius) - b.y
            b.vy = -abs(b.vy)
            events.append("wall")

        # Paddles
        if b.vx < 0 and self._hits(self.left, b):
            self._bounce(self.left, b, +1)
            events.append("paddle")
        elif b.vx > 0 and self._hits(self.right, b):
            self._bounce(self.right, b, -1)
            events.append("paddle")

        # Scoring: the ball completely left the arena behind a paddle.
        if b.x + b.radius < 0:
            self.score_right += 1
            events.append("score_right")
            self._after_point(serve_toward=-1)
        elif b.x - b.radius > self.width:
            self.score_left += 1
            events.append("score_left")
            self._after_point(serve_toward=+1)
        if self.winner:
            events.append("win")
        return events

    def _hits(self, p: Paddle, b: Ball) -> bool:
        if abs(b.y - p.y) > p.height / 2 + b.radius:
            return False
        if p is self.left:
            return b.x >= p.x and b.x - b.radius <= p.x + p.width / 2
        return b.x <= p.x and b.x + b.radius >= p.x - p.width / 2

    def _bounce(self, p: Paddle, b: Ball, direction: int) -> None:
        """Outgoing angle depends on where the ball hit: centre = straight, edge = steep."""
        offset = max(-1.0, min(1.0, (b.y - p.y) / (p.height / 2)))
        angle = offset * C.PONG_MAX_BOUNCE_ANGLE
        speed = min(b.speed * C.PONG_BALL_SPEEDUP, C.PONG_BALL_MAX_SPEED)
        b.vx = direction * speed * math.cos(angle)
        b.vy = speed * math.sin(angle)
        # Push the ball out of the paddle so it can never get stuck inside it.
        b.x = p.x + direction * (p.width / 2 + b.radius)

    def _after_point(self, serve_toward: int) -> None:
        if self.score_left >= self.win_score:
            self.winner = "left"
        elif self.score_right >= self.win_score:
            self.winner = "right"
        b = self.ball
        if self.winner:
            b.x, b.y, b.vx, b.vy = self.width / 2, self.height / 2, 0.0, 0.0
        else:
            self.reset_ball(serve_toward)
