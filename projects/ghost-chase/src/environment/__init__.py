"""Independent Ghost Chase simulation package."""

from .entities import (
    Action,
    Apple,
    EntityType,
    GameResult,
    GameState,
    Ghost,
    MovingEntity,
    Obstacle,
    Runner,
    RunnerOutcome,
    SpeedModifier,
    TerminationReason,
    Vector2,
)

from .physics import (
    advance_entity,
    apple_contact_time,
    apply_apple_boost,
    capture_contact_time,
    circle_overlaps_obstacle,
    circles_overlap,
    clamp,
    consume_apple,
    expire_modifiers,
    get_effective_speed,
    get_speed_multiplier,
    get_vertical_velocity,
    interpolate_position,
    obstacle_contact_time,
    prune_obstacle_history,
    swept_circle_circle_contact_time,
    swept_circle_obstacle_contact_time,
    try_apply_obstacle_penalty,
)

from .obstacle_generator import (
    ObstacleSection,
    Passage,
    WorldGenerator,
)

from .environment import (
    CONTACT_TIME_TOLERANCE,
    ContactEvent,
    EntityObservation,
    GhostChaseEnvironment,
    ModifierExpired,
    StepEvents,
)


__all__ = [
    # Entities
    "Action",
    "Apple",
    "EntityType",
    "GameResult",
    "GameState",
    "Ghost",
    "MovingEntity",
    "Obstacle",
    "Runner",
    "RunnerOutcome",
    "SpeedModifier",
    "TerminationReason",
    "Vector2",

    # Physics
    "advance_entity",
    "apple_contact_time",
    "apply_apple_boost",
    "capture_contact_time",
    "circle_overlaps_obstacle",
    "circles_overlap",
    "clamp",
    "consume_apple",
    "expire_modifiers",
    "get_effective_speed",
    "get_speed_multiplier",
    "get_vertical_velocity",
    "interpolate_position",
    "obstacle_contact_time",
    "prune_obstacle_history",
    "swept_circle_circle_contact_time",
    "swept_circle_obstacle_contact_time",
    "try_apply_obstacle_penalty",

    # Procedural generation
    "ObstacleSection",
    "Passage",
    "WorldGenerator",

    # Simulation
    "CONTACT_TIME_TOLERANCE",
    "ContactEvent",
    "EntityObservation",
    "GhostChaseEnvironment",
    "ModifierExpired",
    "StepEvents",
]
