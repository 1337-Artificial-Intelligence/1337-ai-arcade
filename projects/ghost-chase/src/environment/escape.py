"""The finite exit and its swept contacts. All times are simulation ticks."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

from .entities import Vector2
from .physics import interpolate_position, swept_circle_circle_contact_time


@dataclass(frozen=True, slots=True)
class ExitDoor:
    # x is the entry plane for runner centers. The ghost stops at the rear wall.
    x: float
    y: float
    width: float
    height: float
    unlock_tick: int
    deadline_tick: int
    progress_origin: float

    def unlocked(self, tick):
        return tick >= self.unlock_tick

    def entry_band(self, radius):
        half = self.height / 2 - radius
        return self.y - half, self.y + half


def prepare_exit(config, state):
    e, game = config.escape, config.game
    front = max(
        max(r.right for r in state.active_runners),
        state.ghost.right if state.ghost else 0,
        max((o.right for o in state.obstacles), default=0),
        max((a.x + a.radius for a in state.apples), default=0),
    )
    unlock = game.match_duration_ticks
    x = max(front + e.approach_length, max(r.x for r in state.active_runners) + e.preview_distance)
    return ExitDoor(x, config.world.height / 2, e.door_width,
                    e.door_height, unlock, unlock + game.seconds_to_ticks(e.grace_seconds),
                    min(r.x for r in state.active_runners))


def unlock_window(door, runners, config):
    """At unlock reserve travel at the slowest supported speed, then alignment."""
    if config.escape.window_policy == "fixed":
        return door
    p, game = config.physics, config.game
    slow = min(p.max_speed_multiplier, max(p.min_speed_multiplier, p.obstacle_speed_multiplier))
    required = config.escape.grace_seconds
    for r in runners:
        if r.escaped:
            continue
        lo, hi = door.entry_band(r.radius)
        # Even if obstacles force arrival at the opposite wall, steering at the
        # gate can reach the aperture. Include one held decision for reaction.
        vertical = max(lo - r.radius, config.world.height - r.radius - hi)
        travel = max(0.0, door.x - r.x) / (r.base_speed * slow)
        required = max(required, travel + vertical / r.vertical_speed + 1 / game.agent_decision_hz)
    return replace(door, deadline_tick=door.unlock_tick + ceil(required * game.simulation_hz))


def wall_time(start, end, wall):
    if end.x <= wall:
        return 1.0
    return max(0.0, (wall - start.x) / (end.x - start.x)) if end.x > start.x else 0.0


def position_at(start, end, wall, t):
    p = interpolate_position(start.position, end.position, t)
    return Vector2(min(wall, p.x), p.y)


def entry_fraction(r, projected, door, tick):
    if tick + 1 < door.unlock_tick or projected.x < door.x:
        return None
    start = max(wall_time(r, projected, door.x) if r.x < door.x else 0.0,
                float(tick < door.unlock_tick))
    lo, hi = door.entry_band(r.radius)
    dy = projected.y - r.y
    if dy == 0:
        return start if lo <= r.y <= hi else None
    a, b = sorted(((lo - r.y) / dy, (hi - r.y) / dy))
    t = max(start, a)
    return t if t <= min(1.0, b) else None


def gate_capture(ghost, ghost_end, runner, runner_end, door):
    """Split both paths at their walls so a blocked entity can still move vertically."""
    gw = door.x + door.width
    times = sorted({0.0, wall_time(ghost, ghost_end, gw),
                    wall_time(runner, runner_end, door.x), 1.0})
    for start, end in zip(times, times[1:]):
        hit = swept_circle_circle_contact_time(
            position_at(ghost, ghost_end, gw, start), position_at(ghost, ghost_end, gw, end),
            ghost.capture_radius, position_at(runner, runner_end, door.x, start),
            position_at(runner, runner_end, door.x, end), runner.radius)
        if hit is not None:
            return start + hit * (end - start)
    return None
