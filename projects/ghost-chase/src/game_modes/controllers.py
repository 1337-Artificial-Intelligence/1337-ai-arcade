"""Controller interfaces and scripted policies for Ghost Chase."""

from __future__ import annotations
from typing import Protocol

from src.config import Config, DEFAULT_CONFIG
from src.environment import (
    Action,
    EntityObservation,
    Obstacle,
)


class Controller(Protocol):
    """Interface shared by scripted and learned controllers."""

    def select_action(
        self,
        observation: EntityObservation,
    ) -> Action:
        ...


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

        # Prefer runners that are still ahead of the ghost.
        # Once a runner is completely behind the ghost,
        # the current physics cannot guarantee recovery.
        candidates = [
            runner
            for runner in runners
            if runner.x >= ghost.x
        ] or list(runners)

        target = min(
            candidates,
            key=lambda runner: (
                ghost.position.distance_to(runner.position),
                runner.x,
                runner.y,
            ),
        )

        prediction_time = 0.12

        target_y = (
            target.y
            + target.velocity.y * prediction_time
        )

        target_y = max(
            ghost.radius,
            min(
                observation.world_height - ghost.radius,
                target_y,
            ),
        )

        dead_zone = (
            ghost.vertical_speed
            / self.config.game.agent_decision_hz
            / 2.0
        )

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
    ) -> tuple[Obstacle, ...]:
        runner = observation.entity

        upcoming = [
            obstacle
            for obstacle in observation.obstacles
            if obstacle.right >= runner.left
        ]

        if not upcoming:
            return ()

        first_x = min(
            obstacle.x
            for obstacle in upcoming
        )

        return tuple(
            sorted(
                (
                    obstacle
                    for obstacle in upcoming
                    if abs(obstacle.x - first_x) < 1e-6
                ),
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

        decision_displacement = (
            runner.vertical_speed
            / self.config.game.agent_decision_hz
        )

        dead_zone = decision_displacement / 2.0

        intervals = self._safe_intervals(
            section,
            observation.world_height,
            runner.radius,
            margin=decision_displacement + 2.0,
        )

        if not intervals:
            return Action.STAY

        # Prefer a nearby passage and aim for its center,
        # providing clearance on either side.
        target_y = min(
            (
                (minimum + maximum) / 2.0
                for minimum, maximum in intervals
            ),
            key=lambda y: abs(y - runner.y),
        )

        # Only pursue apples that are reasonably close,
        # navigable and reachable before passing them.
        max_speed = (
            runner.base_speed
            * self.config.physics.max_speed_multiplier
        )

        lookahead = 450.0

        if section:
            # Do not pursue apples beyond the next section.
            lookahead = min(
                lookahead,
                max(0.0, section[0].right - runner.x),
            )

        candidates = []

        for apple in observation.apples:
            dx = apple.x - runner.x

            if not 0.0 < dx <= lookahead:
                continue

            if not any(
                minimum <= apple.y <= maximum
                for minimum, maximum in intervals
            ):
                continue

            time_available = dx / max_speed

            vertical_distance = abs(
                apple.y - runner.y
            )

            if vertical_distance > (
                runner.vertical_speed * time_available
            ):
                continue

            # Prefer closer apples requiring less steering.
            cost = dx + vertical_distance

            candidates.append((cost, apple.y))

        if candidates:
            _, target_y = min(candidates)

        return action_towards(
            runner.y,
            target_y,
            dead_zone,
        )
