"""Simulation entities and state definitions for Ghost Chase."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .escape import ExitDoor

import math

# Enums
class Action(IntEnum):
    """Discrete movement actions available to all controllers."""

    MOVE_UP = 0
    STAY = 1
    MOVE_DOWN = 2


class EntityType(str, Enum):
    RUNNER = "runner"
    GHOST = "ghost"
    OBSTACLE = "obstacle"
    APPLE = "apple"


class TerminationReason(str, Enum):
    """Controller-independent match termination reasons."""

    CAPTURE = "capture"
    ESCAPED = "escaped"
    ESCAPE_EXPIRED = "escape_expired"
    TIMEOUT = "timeout"
    ABORTED = "aborted"


class RunnerOutcome(str, Enum):
    """Outcome of a match from an individual runner's perspective."""

    WIN = "win"
    LOSS = "loss"
    DRAW = "draw"
    ABORTED = "aborted"

# Validation helpers
def _validate_id(entity_id: str) -> None:
    if not isinstance(entity_id, str) or not entity_id.strip():
        raise ValueError("Entity ID must be a non-empty string.")


def _validate_number(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")


def _validate_positive(name: str, value: float) -> None:
    _validate_number(name, value)

    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def _validate_tick(tick: int) -> None:
    if type(tick) is not int or tick < 0:
        raise ValueError(
            "Simulation tick must be a non-negative integer."
        )


def _validate_frequency(frequency: int) -> None:
    if type(frequency) is not int or frequency <= 0:
        raise ValueError(
            "Simulation frequency must be a positive integer."
        )

# Position and velocity
@dataclass(frozen=True, slots=True)
class Vector2:
    """Immutable two-dimensional numerical vector."""

    x: float = 0.0
    y: float = 0.0

    def __post_init__(self) -> None:
        _validate_number("x", self.x)
        _validate_number("y", self.y)

    @property
    def magnitude(self) -> float:
        return math.hypot(self.x, self.y)

    def distance_to(self, other: Vector2) -> float:
        return math.hypot(
            self.x - other.x,
            self.y - other.y,
        )

    def __add__(self, other: Vector2) -> Vector2:
        if not isinstance(other, Vector2):
            return NotImplemented

        return Vector2(
            self.x + other.x,
            self.y + other.y,
        )

    def __sub__(self, other: Vector2) -> Vector2:
        if not isinstance(other, Vector2):
            return NotImplemented

        return Vector2(
            self.x - other.x,
            self.y - other.y,
        )

    def __mul__(self, scalar: float) -> Vector2:
        return Vector2(
            self.x * scalar,
            self.y * scalar,
        )

    __rmul__ = __mul__

# Speed modifiers
@dataclass(frozen=True, slots=True)
class SpeedModifier:
    """Temporary speed multiplier with an absolute expiry tick."""

    multiplier: float
    expires_at_tick: int

    def __post_init__(self) -> None:
        _validate_positive(
            "multiplier",
            self.multiplier,
        )
        _validate_tick(self.expires_at_tick)

    def is_active(self, current_tick: int) -> bool:
        _validate_tick(current_tick)

        return current_tick < self.expires_at_tick

    def remaining_ticks(self, current_tick: int) -> int:
        _validate_tick(current_tick)

        return max(
            0,
            self.expires_at_tick - current_tick,
        )

    def remaining_seconds(
        self,
        current_tick: int,
        simulation_hz: int,
    ) -> float:
        _validate_frequency(simulation_hz)

        return (
            self.remaining_ticks(current_tick)
            / simulation_hz
        )

# Moving entities
@dataclass(frozen=True, slots=True, kw_only=True)
class MovingEntity:
    """Physical state shared by runners and ghosts."""

    entity_id: str

    position: Vector2

    radius: float

    base_speed: float
    vertical_speed: float

    velocity: Vector2 = field(default_factory=Vector2)

    boost: SpeedModifier | None = None

    def __post_init__(self) -> None:
        _validate_id(self.entity_id)

        _validate_positive("radius", self.radius)
        _validate_positive("base_speed", self.base_speed)
        _validate_positive(
            "vertical_speed",
            self.vertical_speed,
        )

        if not isinstance(self.position, Vector2):
            raise TypeError("position must be a Vector2.")

        if not isinstance(self.velocity, Vector2):
            raise TypeError("velocity must be a Vector2.")

        if self.boost is not None:
            if not isinstance(self.boost, SpeedModifier):
                raise TypeError(
                    "boost must be a SpeedModifier."
                )

            if self.boost.multiplier <= 1.0:
                raise ValueError(
                    "Boost multiplier must exceed 1."
                )

    @property
    def x(self) -> float:
        return self.position.x

    @property
    def y(self) -> float:
        return self.position.y

    @property
    def left(self) -> float:
        return self.x - self.radius

    @property
    def right(self) -> float:
        return self.x + self.radius

    @property
    def top(self) -> float:
        return self.y - self.radius

    @property
    def bottom(self) -> float:
        return self.y + self.radius

    @property
    def diameter(self) -> float:
        return self.radius * 2.0

    def has_active_boost(self, current_tick: int) -> bool:
        return (
            self.boost is not None
            and self.boost.is_active(current_tick)
        )

# Runner
@dataclass(frozen=True, slots=True, kw_only=True)
class Runner(MovingEntity):
    """
    Physical state of a runner.

    This entity does not identify whether its controller
    is human, scripted or reinforcement-learning based.
    """

    alive: bool = True
    escaped_at: float | None = None  # Fractional simulation tick of successful entry.

    @property
    def escaped(self) -> bool:
        return self.escaped_at is not None


    penalty: SpeedModifier | None = None

    # Obstacles that have already penalized this runner.
    penalized_obstacle_ids: frozenset[str] = field(
        default_factory=frozenset
    )

    # Earliest tick at which another obstacle penalty is allowed.
    next_penalty_tick: int = 0

    def __post_init__(self) -> None:
        MovingEntity.__post_init__(self)

        _validate_tick(self.next_penalty_tick)

        if type(self.alive) is not bool:
            raise TypeError("alive must be a boolean.")

        if self.penalty is not None:
            if not isinstance(self.penalty, SpeedModifier):
                raise TypeError(
                    "penalty must be a SpeedModifier."
                )

            if not 0.0 < self.penalty.multiplier < 1.0:
                raise ValueError(
                    "Penalty multiplier must be between 0 and 1."
                )

        if not isinstance(
            self.penalized_obstacle_ids,
            frozenset,
        ):
            raise TypeError(
                "penalized_obstacle_ids must be a frozenset."
            )

        for obstacle_id in self.penalized_obstacle_ids:
            _validate_id(obstacle_id)

    @property
    def entity_type(self) -> EntityType:
        return EntityType.RUNNER

    def has_active_penalty(self, current_tick: int) -> bool:
        return (
            self.penalty is not None
            and self.penalty.is_active(current_tick)
        )

# Ghost
@dataclass(frozen=True, slots=True, kw_only=True)
class Ghost(MovingEntity):
    """Physical state of the ghost pursuing the runners."""

    capture_radius: float
    # Previous tick's target. Only used to retain a near-equal interception.
    target_id: str | None = None

    def __post_init__(self) -> None:
        MovingEntity.__post_init__(self)

        _validate_positive(
            "capture_radius",
            self.capture_radius,
        )

    @property
    def entity_type(self) -> EntityType:
        return EntityType.GHOST

# Obstacle
@dataclass(frozen=True, slots=True, kw_only=True)
class Obstacle:
    """Axis-aligned rectangular obstacle in world coordinates."""

    entity_id: str

    # Position represents the top-left corner.
    position: Vector2

    width: float
    height: float

    def __post_init__(self) -> None:
        _validate_id(self.entity_id)

        _validate_positive("width", self.width)
        _validate_positive("height", self.height)

        if not isinstance(self.position, Vector2):
            raise TypeError("position must be a Vector2.")

    @property
    def entity_type(self) -> EntityType:
        return EntityType.OBSTACLE

    @property
    def x(self) -> float:
        return self.position.x

    @property
    def y(self) -> float:
        return self.position.y

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def top(self) -> float:
        return self.y

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def center(self) -> Vector2:
        return Vector2(
            self.x + self.width / 2.0,
            self.y + self.height / 2.0,
        )

# Apple
@dataclass(frozen=True, slots=True, kw_only=True)
class Apple:
    """Shared consumable speed-boost resource."""

    entity_id: str

    # Position represents the center.
    position: Vector2

    radius: float

    consumed: bool = False

    def __post_init__(self) -> None:
        _validate_id(self.entity_id)
        _validate_positive("radius", self.radius)

        if not isinstance(self.position, Vector2):
            raise TypeError("position must be a Vector2.")

        if type(self.consumed) is not bool:
            raise TypeError("consumed must be a boolean.")

    @property
    def entity_type(self) -> EntityType:
        return EntityType.APPLE

    @property
    def x(self) -> float:
        return self.position.x

    @property
    def y(self) -> float:
        return self.position.y

# Match result
@dataclass(frozen=True, slots=True, kw_only=True)
class GameResult:
    """
    Final result of a completed or aborted match.

    Supports one-runner and two-runner environments without
    depending on human or AI controller identities.
    """

    reason: TerminationReason

    tick: int
    simulation_hz: int

    runner_ids: tuple[str, ...]

    captured_runner_ids: tuple[str, ...] = ()
    escaped_runner_ids: tuple[str, ...] = ()
    contact_fraction: float = 1.0

    def __post_init__(self) -> None:
        _validate_tick(self.tick)
        _validate_frequency(self.simulation_hz)

        if not isinstance(self.reason, TerminationReason):
            raise TypeError(
                "reason must be a TerminationReason."
            )

        if not isinstance(self.runner_ids, tuple):
            raise TypeError("runner_ids must be a tuple.")

        if not isinstance(self.captured_runner_ids, tuple):
            raise TypeError(
                "captured_runner_ids must be a tuple."
            )

        if not 1 <= len(self.runner_ids) <= 2:
            raise ValueError(
                "A match must contain one or two runners."
            )

        for runner_id in self.runner_ids:
            _validate_id(runner_id)

        if len(set(self.runner_ids)) != len(self.runner_ids):
            raise ValueError("Runner IDs must be unique.")

        escaped = set(self.escaped_runner_ids)
        if (len(escaped) != len(self.escaped_runner_ids) or not escaped.issubset(self.runner_ids)
                or escaped.intersection(self.captured_runner_ids)):
            raise ValueError("Invalid escaped runner history.")
        captured = set(self.captured_runner_ids)

        if len(captured) != len(self.captured_runner_ids):
            raise ValueError(
                "Captured runner IDs must be unique."
            )

        if not captured.issubset(self.runner_ids):
            raise ValueError(
                "Captured runner does not belong to the match."
            )

        if self.reason is TerminationReason.CAPTURE:
            if not captured:
                raise ValueError(
                    "Capture termination requires a captured runner."
                )

        elif captured:
            raise ValueError(
                "Only capture termination may contain captured runners."
            )

    @property
    def elapsed_seconds(self) -> float:
        return (self.tick - 1 + self.contact_fraction) / self.simulation_hz

    @property
    def surviving_runner_ids(self) -> tuple[str, ...]:
        return tuple(
            runner_id
            for runner_id in self.runner_ids
            if runner_id not in self.captured_runner_ids
        )

    @property
    def is_draw(self) -> bool:
        return (
            self.reason is TerminationReason.CAPTURE
            and len(self.captured_runner_ids) == 2
        )

    @property
    def ghost_succeeded(self) -> bool | None:
        """Whether the ghost achieved its capture objective."""

        if self.reason is TerminationReason.ABORTED:
            return None

        return self.reason is TerminationReason.CAPTURE

    def outcome_for_runner(
        self,
        runner_id: str,
    ) -> RunnerOutcome:
        """Resolve the result from a particular runner's perspective."""

        if runner_id not in self.runner_ids:
            raise KeyError(
                f"Unknown runner: {runner_id}"
            )

        if runner_id in self.escaped_runner_ids:
            return RunnerOutcome.WIN
        if self.reason is TerminationReason.ESCAPE_EXPIRED:
            return RunnerOutcome.LOSS
        if self.reason is TerminationReason.ABORTED:
            return RunnerOutcome.ABORTED

        if self.is_draw:
            return RunnerOutcome.DRAW

        if runner_id in self.captured_runner_ids:
            return RunnerOutcome.LOSS

        return RunnerOutcome.WIN

    @property
    def winning_runner_ids(self) -> tuple[str, ...]:
        return tuple(
            runner_id
            for runner_id in self.runner_ids
            if (
                self.outcome_for_runner(runner_id)
                is RunnerOutcome.WIN
            )
        )

# Simulation state
@dataclass(frozen=True, slots=True, kw_only=True)
class GameState:
    """Immutable snapshot of the complete simulation state."""

    runners: tuple[Runner, ...]

    simulation_hz: int

    ghost: Ghost | None = None

    obstacles: tuple[Obstacle, ...] = ()
    apples: tuple[Apple, ...] = ()

    tick: int = 0

    # None means the match has not ended.
    result: GameResult | None = None
    door: ExitDoor | None = None

    def __post_init__(self) -> None:
        _validate_tick(self.tick)
        _validate_frequency(self.simulation_hz)

        for collection, expected_type in (
            (self.runners, Runner),
            (self.obstacles, Obstacle),
            (self.apples, Apple),
        ):
            if not isinstance(collection, tuple):
                raise TypeError(
                    "Entity collections must be immutable tuples."
                )

            if not all(
                isinstance(entity, expected_type)
                for entity in collection
            ):
                raise TypeError(
                    f"Invalid entity in {expected_type.__name__} collection."
                )

        if not 1 <= len(self.runners) <= 2:
            raise ValueError(
                "Game state requires one or two runners."
            )

        if self.ghost is not None and not isinstance(
            self.ghost,
            Ghost,
        ):
            raise TypeError("ghost must be a Ghost.")

        all_ids = [
            entity.entity_id
            for entity in (
                *self.runners,
                *self.obstacles,
                *self.apples,
            )
        ]

        if self.ghost is not None:
            all_ids.append(self.ghost.entity_id)

        if len(set(all_ids)) != len(all_ids):
            raise ValueError(
                "All entity IDs must be unique."
            )

        dead_runner_ids = {
            runner.entity_id
            for runner in self.runners
            if not runner.alive
        }

        if self.result is None:
            if dead_runner_ids:
                raise ValueError(
                    "A running match cannot contain captured runners."
                )

            return

        if not isinstance(self.result, GameResult):
            raise TypeError("result must be a GameResult.")

        if self.result.tick != self.tick:
            raise ValueError(
                "Result tick must match the game state tick."
            )

        if self.result.simulation_hz != self.simulation_hz:
            raise ValueError(
                "Result and state must use the same simulation frequency."
            )

        if set(self.result.runner_ids) != set(self.runner_ids):
            raise ValueError(
                "Result runner IDs must match the game state."
            )

        if dead_runner_ids != set(
            self.result.captured_runner_ids
        ):
            raise ValueError(
                "Captured runner states must agree with the result."
            )

        if (
            self.result.reason is TerminationReason.CAPTURE
            and self.ghost is None
        ):
            raise ValueError(
                "A capture result requires a ghost."
            )

    @property
    def instant_tick(self) -> float:
        """Physical instant of this snapshot, including fractional terminal contacts."""
        return self.tick - 1 + self.result.contact_fraction if self.result else self.tick

    @property
    def elapsed_seconds(self) -> float:
        return self.instant_tick / self.simulation_hz

    @property
    def is_finished(self) -> bool:
        return self.result is not None

    @property
    def runner_ids(self) -> tuple[str, ...]:
        return tuple(
            runner.entity_id
            for runner in self.runners
        )

    @property
    def active_runners(self) -> tuple[Runner, ...]:
        return tuple(
            runner
            for runner in self.runners
            if runner.alive and not runner.escaped
        )

    @property
    def active_apples(self) -> tuple[Apple, ...]:
        return tuple(
            apple
            for apple in self.apples
            if not apple.consumed
        )

    def reason_for(self, entity_id: str) -> str | None:
        if self.get_runner(entity_id).escaped:
            return "escaped"
        if self.result is None:
            return None
        if self.result.is_draw:
            return "simultaneous_capture"
        if self.result.reason is TerminationReason.CAPTURE:
            return "capture" if entity_id in self.result.captured_runner_ids else "opponent_capture"
        return self.result.reason.value

    def get_runner(self, entity_id: str) -> Runner:
        for runner in self.runners:
            if runner.entity_id == entity_id:
                return runner

        raise KeyError(f"Unknown runner: {entity_id}")

    def remaining_seconds(
        self,
        match_duration_ticks: int,
    ) -> float:
        _validate_tick(match_duration_ticks)

        remaining_ticks = max(
            0,
            match_duration_ticks - self.instant_tick,
        )

        return remaining_ticks / self.simulation_hz
