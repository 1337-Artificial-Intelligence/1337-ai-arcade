"""Independent physics engine for Ghost Chase."""

from __future__ import annotations

from typing import Iterable, TypeVar
from dataclasses import replace

from src.config import Config, PhysicsConfig
from .entities import (
    Action,
    Apple,
    Ghost,
    MovingEntity,
    Obstacle,
    Runner,
    SpeedModifier,
    Vector2,
)

import math


EntityT = TypeVar("EntityT", bound=MovingEntity)

# Helpers
def clamp(
    value: float,
    minimum: float,
    maximum: float,
) -> float:
    """Restrict a value to an inclusive interval."""

    if minimum > maximum:
        raise ValueError("Invalid clamp interval.")

    return max(minimum, min(value, maximum))

def _validate_tick(tick: int) -> None:
    if type(tick) is not int or tick < 0:
        raise ValueError(
            "Simulation tick must be a non-negative integer."
        )

def _validate_radius(radius: float) -> None:
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(
            "Collision radius must be finite and non-negative."
        )

def _is_active_entity(entity: MovingEntity) -> bool:
    return not isinstance(entity, Runner) or entity.alive


# Speed modifiers
def get_speed_multiplier(
    entity: MovingEntity,
    current_tick: int,
    physics: PhysicsConfig,
) -> float:
    """
    Calculate the combined horizontal speed multiplier.

    Boosts and penalties can coexist, but modifiers of the
    same type do not stack.
    """

    _validate_tick(current_tick)

    multiplier = 1.0

    if (
        entity.boost is not None
        and entity.boost.is_active(current_tick)
    ):
        multiplier *= entity.boost.multiplier

    if isinstance(entity, Runner):
        if (
            entity.penalty is not None
            and entity.penalty.is_active(current_tick)
        ):
            multiplier *= entity.penalty.multiplier

    return clamp(
        multiplier,
        physics.min_speed_multiplier,
        physics.max_speed_multiplier,
    )

def get_effective_speed(
    entity: MovingEntity,
    current_tick: int,
    physics: PhysicsConfig,
) -> float:
    """Return the entity's effective horizontal movement speed."""

    _validate_tick(current_tick)

    if not _is_active_entity(entity):
        return 0.0

    speed = entity.base_speed * get_speed_multiplier(entity, current_tick, physics)
    if isinstance(entity, Ghost) and entity.recovering:
        # Even an active boost must leave room for a penalized runner to catch up.
        cap = physics.runner_base_speed * physics.min_speed_multiplier * physics.recovery_speed_fraction
        return min(speed, cap)
    return speed


def expire_modifiers(
    entity: EntityT,
    current_tick: int,
) -> EntityT:
    """Remove expired speed modifiers from an immutable entity."""

    _validate_tick(current_tick)

    updated = entity

    if (
        updated.boost is not None
        and not updated.boost.is_active(current_tick)
    ):
        updated = replace(updated, boost=None)

    if isinstance(updated, Runner):
        if (
            updated.penalty is not None
            and not updated.penalty.is_active(current_tick)
        ):
            updated = replace(updated, penalty=None)

    return updated


# Movement
def get_vertical_velocity(
    entity: MovingEntity,
    action: Action,
) -> float:
    """Convert a discrete action into vertical velocity."""

    if not isinstance(action, Action):
        raise ValueError(f"Invalid movement action: {action!r}")

    if action is Action.MOVE_UP:
        return -entity.vertical_speed

    if action is Action.MOVE_DOWN:
        return entity.vertical_speed

    return 0.0

def advance_entity(
    entity: EntityT,
    action: Action,
    current_tick: int,
    config: Config,
) -> EntityT:
    """
    Advance an entity by exactly one simulation tick.

    The input represents the entity at current_tick.
    The returned entity represents its movement to current_tick + 1.

    Horizontal movement is automatic. Vertical movement is
    controlled by the selected action.

    Movement does not resolve obstacle collisions, apple
    collection or ghost captures.
    """

    _validate_tick(current_tick)

    if not isinstance(action, Action):
        raise ValueError(f"Invalid movement action: {action!r}")

    entity = expire_modifiers(entity, current_tick)

    if not _is_active_entity(entity):
        return expire_modifiers(
            replace(entity, velocity=Vector2()),
            current_tick + 1,
        )

    dt = config.game.delta_time

    horizontal_speed = get_effective_speed(
        entity,
        current_tick,
        config.physics,
    )

    vertical_velocity = get_vertical_velocity(
        entity,
        action,
    )

    minimum_y = entity.radius
    maximum_y = config.world.height - entity.radius

    if minimum_y > maximum_y:
        raise ValueError(
            "Entity does not fit within the world."
        )

    if not minimum_y <= entity.y <= maximum_y:
        raise ValueError(
            "Entity starts outside the vertical world boundaries."
        )

    next_x = entity.x + horizontal_speed * dt

    next_y = clamp(
        entity.y + vertical_velocity * dt,
        minimum_y,
        maximum_y,
    )

    # Store the actual average velocity during this tick,
    # accounting for vertical boundary clamping.
    actual_velocity = Vector2(
        horizontal_speed,
        (next_y - entity.y) / dt,
    )

    updated = replace(
        entity,
        position=Vector2(next_x, next_y),
        velocity=actual_velocity,
    )

    return expire_modifiers(
        updated,
        current_tick + 1,
    )

def interpolate_position(
    start: Vector2,
    end: Vector2,
    fraction: float,
) -> Vector2:
    """Find a position along a simulation tick's movement segment."""

    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(
            "Interpolation fraction must be between 0 and 1."
        )

    return Vector2(
        start.x + (end.x - start.x) * fraction,
        start.y + (end.y - start.y) * fraction,
    )

# Static collision detection
def circles_overlap(
    first_center: Vector2,
    first_radius: float,
    second_center: Vector2,
    second_radius: float,
) -> bool:
    """
    Determine whether two circles overlap or touch.

    Tangential contact counts as a collision.
    """

    _validate_radius(first_radius)
    _validate_radius(second_radius)

    radius_sum = first_radius + second_radius

    dx = first_center.x - second_center.x
    dy = first_center.y - second_center.y

    return (
        dx * dx + dy * dy
        <= radius_sum * radius_sum
    )

def circle_overlaps_obstacle(
    center: Vector2,
    radius: float,
    obstacle: Obstacle,
) -> bool:
    """Determine whether a circle overlaps a rectangular obstacle."""

    _validate_radius(radius)

    closest_x = clamp(
        center.x,
        obstacle.left,
        obstacle.right,
    )

    closest_y = clamp(
        center.y,
        obstacle.top,
        obstacle.bottom,
    )

    dx = center.x - closest_x
    dy = center.y - closest_y

    return dx * dx + dy * dy <= radius * radius

# Swept collision detection
def _segment_circle_contact_time(
    start: Vector2,
    end: Vector2,
    center: Vector2,
    radius: float,
) -> float | None:
    """
    Find the first contact between a line segment and a circle.

    Returns a normalized time in [0, 1], or None.
    """

    dx = end.x - start.x
    dy = end.y - start.y

    fx = start.x - center.x
    fy = start.y - center.y

    a = dx * dx + dy * dy

    # Already overlapping at the start of the timestep.
    c = fx * fx + fy * fy - radius * radius

    if c <= 0.0:
        return 0.0

    if a == 0.0:
        return None

    # Quadratic equation:
    #
    # a*t^2 + 2*b*t + c = 0
    #
    b = fx * dx + fy * dy

    # The segment is moving away from the circle.
    if b >= 0.0:
        return None

    discriminant = b * b - a * c

    if discriminant < 0.0:
        return None

    root = math.sqrt(discriminant)

    # Numerically stable equivalent of:
    # (-b - sqrt(discriminant)) / a
    denominator = -b + root

    if denominator <= 0.0:
        return None

    contact_time = c / denominator

    if 0.0 <= contact_time <= 1.0:
        return contact_time

    return None

def _segment_aabb_contact_time(
    start: Vector2,
    end: Vector2,
    left: float,
    right: float,
    top: float,
    bottom: float,
) -> float | None:
    """
    Find the first intersection between a segment and an
    axis-aligned bounding box using the slab method.
    """

    t_enter = 0.0
    t_exit = 1.0

    dx = end.x - start.x
    dy = end.y - start.y

    for origin, direction, minimum, maximum in (
        (start.x, dx, left, right),
        (start.y, dy, top, bottom),
    ):
        if direction == 0.0:
            if origin < minimum or origin > maximum:
                return None

            continue

        first = (minimum - origin) / direction
        second = (maximum - origin) / direction

        near = min(first, second)
        far = max(first, second)

        t_enter = max(t_enter, near)
        t_exit = min(t_exit, far)

        if t_enter > t_exit:
            return None

    return t_enter

def swept_circle_circle_contact_time(
    first_start: Vector2,
    first_end: Vector2,
    first_radius: float,
    second_start: Vector2,
    second_end: Vector2,
    second_radius: float,
) -> float | None:
    """
    Find the first contact time between two moving circles.

    Both circles move simultaneously along their respective
    movement segments.

    Relative motion transforms the problem into a moving
    point intersecting a stationary circle.
    """

    _validate_radius(first_radius)
    _validate_radius(second_radius)

    relative_start = first_start - second_start
    relative_end = first_end - second_end

    return _segment_circle_contact_time(
        relative_start,
        relative_end,
        Vector2(),
        first_radius + second_radius,
    )

def swept_circle_obstacle_contact_time(
    start: Vector2,
    end: Vector2,
    radius: float,
    obstacle: Obstacle,
) -> float | None:
    """
    Find the first contact between a moving circle and a
    stationary rectangular obstacle.

    The obstacle is expanded into a rounded rectangle
    consisting of two rectangular strips and four circles.

    Unlike a simple expanded AABB, this avoids false
    positive collisions near obstacle corners.
    """

    _validate_radius(radius)

    if circle_overlaps_obstacle(
        start,
        radius,
        obstacle,
    ):
        return 0.0

    # Broad-phase rejection.
    if (
        max(start.x, end.x) + radius < obstacle.left
        or min(start.x, end.x) - radius > obstacle.right
        or max(start.y, end.y) + radius < obstacle.top
        or min(start.y, end.y) - radius > obstacle.bottom
    ):
        return None

    left = obstacle.left
    right = obstacle.right
    top = obstacle.top
    bottom = obstacle.bottom

    contact_times: list[float] = []

    # Horizontal expansion.
    horizontal_contact = _segment_aabb_contact_time(
        start,
        end,
        left - radius,
        right + radius,
        top,
        bottom,
    )

    if horizontal_contact is not None:
        contact_times.append(horizontal_contact)

    # Vertical expansion.
    vertical_contact = _segment_aabb_contact_time(
        start,
        end,
        left,
        right,
        top - radius,
        bottom + radius,
    )

    if vertical_contact is not None:
        contact_times.append(vertical_contact)

    # Rounded corners.
    corners = (
        Vector2(left, top),
        Vector2(right, top),
        Vector2(left, bottom),
        Vector2(right, bottom),
    )

    for corner in corners:
        contact_time = _segment_circle_contact_time(
            start,
            end,
            corner,
            radius,
        )

        if contact_time is not None:
            contact_times.append(contact_time)

    if not contact_times:
        return None

    return min(contact_times)


# Gameplay-specific collision detection
def obstacle_contact_time(
    previous: MovingEntity,
    current: MovingEntity,
    obstacle: Obstacle,
) -> float | None:
    """
    Find when a runner contacts an obstacle.

    Ghosts completely ignore obstacle collisions.
    """

    if not isinstance(previous, Runner):
        return None

    if not previous.alive:
        return None

    return swept_circle_obstacle_contact_time(
        previous.position,
        current.position,
        previous.radius,
        obstacle,
    )

def apple_contact_time(
    previous: MovingEntity,
    current: MovingEntity,
    apple: Apple,
) -> float | None:
    """
    Find when a runner or ghost contacts an available apple.

    This function does not consume the apple.
    """

    if apple.consumed:
        return None

    if not _is_active_entity(previous):
        return None

    return swept_circle_circle_contact_time(
        previous.position,
        current.position,
        previous.radius,
        apple.position,
        apple.position,
        apple.radius,
    )

def capture_contact_time(
    previous_ghost: Ghost,
    current_ghost: Ghost,
    previous_runner: Runner,
    current_runner: Runner,
) -> float | None:
    """Find the first contact time between a ghost and a runner."""

    if not previous_runner.alive:
        return None

    return swept_circle_circle_contact_time(
        previous_ghost.position,
        current_ghost.position,
        previous_ghost.capture_radius,
        previous_runner.position,
        current_runner.position,
        previous_runner.radius,
    )


# Collision effects
def apply_apple_boost(
    entity: EntityT,
    effective_tick: int,
    config: Config,
) -> EntityT:
    """
    Apply or refresh an apple speed boost.

    effective_tick is the first simulation tick on which
    the new modifier affects movement.

    Existing boosts are replaced rather than multiplied.
    """

    _validate_tick(effective_tick)

    if not _is_active_entity(entity):
        return entity

    duration_ticks = config.game.seconds_to_ticks(
        config.physics.apple_boost_duration,
    )

    boost = SpeedModifier(
        multiplier=config.physics.apple_speed_multiplier,
        expires_at_tick=effective_tick + duration_ticks,
    )

    return replace(entity, boost=boost)

def consume_apple(
    entity: EntityT,
    apple: Apple,
    effective_tick: int,
    config: Config,
) -> tuple[EntityT, Apple]:
    """
    Consume an available apple and apply its speed boost.

    The caller must resolve collision detection and
    competing collection attempts before calling this.
    """

    _validate_tick(effective_tick)

    if apple.consumed:
        return entity, apple

    if not _is_active_entity(entity):
        return entity, apple

    updated_entity = apply_apple_boost(
        entity,
        effective_tick,
        config,
    )

    updated_apple = replace(
        apple,
        consumed=True,
    )

    return updated_entity, updated_apple

def try_apply_obstacle_penalty(
    entity: EntityT,
    obstacle: Obstacle,
    effective_tick: int,
    config: Config,
) -> tuple[EntityT, bool]:
    """
    Apply an obstacle penalty when permitted.

    Returns:
        Updated entity.
        Whether a new penalty was applied.

    A runner can only receive one penalty from each obstacle.
    The collision cooldown also prevents rapid penalties
    from multiple nearby obstacles.
    """

    _validate_tick(effective_tick)

    if not isinstance(entity, Runner):
        return entity, False

    if not entity.alive:
        return entity, False

    if obstacle.entity_id in entity.penalized_obstacle_ids:
        return entity, False

    if effective_tick < entity.next_penalty_tick:
        return entity, False

    duration_ticks = config.game.seconds_to_ticks(
        config.physics.obstacle_penalty_duration,
    )

    cooldown_ticks = config.game.seconds_to_ticks(
        config.physics.obstacle_collision_cooldown,
    )

    penalty = SpeedModifier(
        multiplier=config.physics.obstacle_speed_multiplier,
        expires_at_tick=effective_tick + duration_ticks,
    )

    updated = replace(
        entity,
        penalty=penalty,
        penalized_obstacle_ids=(
            entity.penalized_obstacle_ids
            | {obstacle.entity_id}
        ),
        next_penalty_tick=effective_tick + cooldown_ticks,
    )

    return updated, True

def prune_obstacle_history(
    runner: Runner,
    active_obstacle_ids: Iterable[str],
) -> Runner:
    """
    Remove history entries for obstacles that no longer exist.

    This prevents collision history from growing indefinitely
    during long-running simulation episodes.
    """

    active_ids = frozenset(active_obstacle_ids)

    retained_ids = (
        runner.penalized_obstacle_ids
        & active_ids
    )

    if retained_ids == runner.penalized_obstacle_ids:
        return runner

    return replace(
        runner,
        penalized_obstacle_ids=retained_ids,
    )
