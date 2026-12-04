"""Controller interfaces and scripted policies for Ghost Chase."""

from __future__ import annotations

from typing import Protocol

from src.config import DEFAULT_CONFIG, Config
from src.environment import (
    Action,
    EntityObservation,
    Obstacle,
)
from src.environment.physics import get_effective_speed


class Controller(Protocol):
    """Interface shared by scripted and learned controllers."""

    def select_action(
        self,
        observation: EntityObservation,
    ) -> Action: ...


def action_towards(
    current_y: float,
    target_y: float,
    dead_zone: float,
) -> Action:
    """Convert a target vertical position into a movement action."""

    difference = target_y - current_y

    if difference < -dead_zone:
        return Action.MOVE_UP

    if difference > dead_zone:
        return Action.MOVE_DOWN

    return Action.STAY


class ScriptedGhostController:
    """
    Baseline pursuit controller.

    Pursues the nearest runner and anticipates its
    vertical movement.

    This controller does not identify human participants.
    """

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
    ) -> None:
        self.config = config

    def select_action(
        self,
        observation: EntityObservation,
    ) -> Action:
        ghost = observation.entity

        runners = observation.other_runners

        if not runners:
            return Action.STAY

        speed = get_effective_speed(ghost, observation.tick, self.config.physics)

        def intercept(runner):
            dx = runner.x - ghost.x
            vx = get_effective_speed(runner, observation.tick, self.config.physics)
            closure = speed - vx
            crossing = dx / closure if dx * closure > 0 else float("inf")
            horizon = min(0.45, crossing)
            y = runner.y + runner.velocity.y * horizon
            section = ScriptedRunnerController._next_section(observation, runner)
            if section and 0 < section[0].x - runner.right < vx * horizon:
                intervals = ScriptedRunnerController._safe_intervals(
                    section,
                    observation.world_height,
                    runner.radius,
                    self.config.world.runner_clearance,
                )
                if intervals:
                    y = min(
                        (max(lo, min(y, hi)) for lo, hi in intervals),
                        key=lambda v: abs(v - y),
                    )
            score = abs(dx) + 0.65 * abs(y - ghost.y) + min(crossing, 2) * 25
            return score, abs(dx), runner.x, runner.y, y

        *_, target_y = min(intercept(r) for r in runners)
        separation = min(abs(r.x - ghost.x) for r in runners)
        if not ghost.recovering and separation > ghost.capture_radius * 3:
            # Spend spare steering time on a boost if contact isn't imminent.
            options = [
                (a.x - ghost.x + abs(a.y - target_y) * 0.3, a.y)
                for a in observation.apples
                if 0 < a.x - ghost.x < min(450, separation + 150)
                and abs(a.y - ghost.y) <= ghost.vertical_speed * (a.x - ghost.x) / speed
            ]
            if options:
                _, target_y = min(options)

        target_y = max(
            ghost.radius,
            min(
                observation.world_height - ghost.radius,
                target_y,
            ),
        )

        dead_zone = ghost.vertical_speed / self.config.game.agent_decision_hz / 2.0

        return action_towards(
            ghost.y,
            target_y,
            dead_zone,
        )


class ScriptedRunnerController:
    """
    Baseline runner controller.

    Selects safe passages through upcoming obstacles
    and collects reachable apples.

    This is a heuristic policy, not a trained AI.
    """

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
    ) -> None:
        self.config = config

    @staticmethod
    def _next_section(
        observation: EntityObservation,
        runner=None,
    ) -> tuple[Obstacle, ...]:
        runner = runner or observation.entity

        upcoming = [
            obstacle
            for obstacle in observation.obstacles
            if obstacle.right >= runner.left
        ]

        if not upcoming:
            return ()

        first_x = min(obstacle.x for obstacle in upcoming)

        return tuple(
            sorted(
                (obstacle for obstacle in upcoming if abs(obstacle.x - first_x) < 1e-6),
                key=lambda obstacle: obstacle.top,
            )
        )

    @staticmethod
    def _safe_intervals(
        obstacles: tuple[Obstacle, ...],
        world_height: float,
        radius: float,
        margin: float,
    ) -> tuple[tuple[float, float], ...]:
        """
        Calculate valid runner-center intervals.

        Clearance includes the runner's physical radius
        and an additional navigation margin.
        """

        clearance = radius + margin

        intervals = []
        cursor = 0.0

        for obstacle in obstacles:
            minimum = cursor + clearance
            maximum = obstacle.top - clearance

            if minimum <= maximum:
                intervals.append((minimum, maximum))

            cursor = max(cursor, obstacle.bottom)

        minimum = cursor + clearance
        maximum = world_height - clearance

        if minimum <= maximum:
            intervals.append((minimum, maximum))

        return tuple(intervals)

    def select_action(
        self,
        observation: EntityObservation,
    ) -> Action:
        runner = observation.entity
        section = self._next_section(observation)
        if not section:
            return Action.STAY
        c = self.config
        quantum = runner.vertical_speed / c.game.agent_decision_hz
        speed = get_effective_speed(runner, observation.tick, c.physics)
        clearance = c.world.runner_clearance
        intervals = self._safe_intervals(
            section, observation.world_height, runner.radius, clearance
        )
        upcoming = [o for o in observation.obstacles if o.x > section[0].x]
        following = ()
        if upcoming:
            next_x = min(o.x for o in upcoming)
            following = self._safe_intervals(
                sorted((o for o in upcoming if o.x == next_x), key=lambda o: o.top),
                observation.world_height,
                runner.radius,
                clearance,
            )
        budget = max(0, section[0].x - runner.right) * runner.vertical_speed / speed
        options = []
        for lo, hi in intervals:
            # Retain a half-step of tolerance around every steering target.
            middle = (lo + hi) / 2
            lo, hi = min(middle, lo + quantum / 2), max(middle, hi - quantum / 2)
            apples = [
                a.y
                for a in observation.apples
                if section[0].x <= a.x <= section[0].right
                and a.x + a.radius >= runner.left
                and lo <= a.y <= hi
            ]
            for y in [middle, max(lo, min(runner.y, hi)), *apples]:
                dy = abs(y - runner.y)
                miss = max(0, dy - budget - quantum / 2)
                future = min((max(l - y, y - h, 0) for l, h in following), default=0)
                threat = observation.ghost
                danger = (
                    max(0, 90 - abs(y - threat.y))
                    * max(0, 1 - abs(runner.x - threat.x) / 240)
                    if threat
                    else 0
                )
                score = dy + 0.6 * future + 0.35 * danger
                if apples and min(abs(y - a) for a in apples) <= quantum / 2:
                    score -= 150
                options.append((miss, score, abs(y - middle), y))
        return (
            action_towards(runner.y, min(options)[-1], quantum / 2)
            if options
            else Action.STAY
        )
