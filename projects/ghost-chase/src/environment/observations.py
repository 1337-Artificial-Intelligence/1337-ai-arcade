"""Fixed-size numerical observations for reinforcement learning."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .passages import geometry_features
from .physics import PursuitPlan, clamp, get_effective_speed, plan_pursuit
from src.config import Config, DEFAULT_CONFIG
from .environment import EntityObservation
from .entities import (
    Ghost,
    MovingEntity,
    Runner,
    SpeedModifier,
)


if TYPE_CHECKING:
    import numpy as np

# Observation layout
OBSERVATION_VERSION = 6

OWN_FEATURES = 9

MAX_OPPONENTS = 2
OPPONENT_FEATURES = 8

# Up to three passages and four walls per generated section.
MAX_OBSTACLES = 8
OBSTACLE_FEATURES = 6

MAX_APPLES = 6
APPLE_FEATURES = 3


OWN_OFFSET = 0

OPPONENT_OFFSET = (
    OWN_OFFSET + OWN_FEATURES
)

OBSTACLE_OFFSET = (
    OPPONENT_OFFSET
    + MAX_OPPONENTS * OPPONENT_FEATURES
)

APPLE_OFFSET = (
    OBSTACLE_OFFSET
    + MAX_OBSTACLES * OBSTACLE_FEATURES
)

ESCAPE_OFFSET = (
    APPLE_OFFSET
    + MAX_APPLES * APPLE_FEATURES
)

ESCAPE_FEATURES = (
    "escape_enabled", "absolute_survival_remaining", "challenge_duration", "door_present",
    "door_dx", "door_dy", "door_height", "door_open", "escape_remaining", "other_escaped", "at_gate",
)
GEOMETRY_OFFSET = ESCAPE_OFFSET + len(ESCAPE_FEATURES)
OBSERVATION_SIZE = GEOMETRY_OFFSET + 49
OBSERVATION_SHAPE = (OBSERVATION_SIZE,)

OBSERVATION_LOW = -1.0
OBSERVATION_HIGH = 1.0


# Normalization helpers
def _signed(value: float, scale: float) -> float:
    """Normalize a signed value into [-1, 1]."""

    return clamp(
        value / scale,
        -1.0,
        1.0,
    )


def _unsigned(value: float, scale: float) -> float:
    """Normalize a non-negative value into [0, 1]."""

    return clamp(
        value / scale,
        0.0,
        1.0,
    )


def _horizontal_speed_scale(config: Config) -> float:
    return max(
        config.physics.runner_base_speed,
        config.physics.ghost_base_speed,
        config.physics.ghost_reverse_speed,
    ) * config.physics.max_speed_multiplier


def _vertical_speed_scale(config: Config) -> float:
    return max(
        config.physics.runner_vertical_speed,
        config.physics.ghost_vertical_speed,
    )


def _modifier_fraction(
    modifier: SpeedModifier | None,
    current_tick: int,
    duration_ticks: int,
) -> float:
    """Normalized remaining modifier duration."""

    if modifier is None:
        return 0.0

    return _unsigned(
        modifier.remaining_ticks(current_tick),
        max(1, duration_ticks),
    )


def _boost_fraction(
    entity: MovingEntity,
    tick: int,
    config: Config,
) -> float:
    return _modifier_fraction(
        entity.boost,
        tick,
        config.game.seconds_to_ticks(
            config.physics.apple_boost_duration
        ),
    )


def _penalty_fraction(
    entity: MovingEntity,
    tick: int,
    config: Config,
) -> float:
    if isinstance(entity, Ghost):
        return 0.0

    return _modifier_fraction(
        entity.penalty,
        tick,
        config.game.seconds_to_ticks(
            config.physics.obstacle_penalty_duration
        ),
    )


def _cooldown_fraction(
    entity: MovingEntity,
    tick: int,
    config: Config,
) -> float:
    if not isinstance(entity, Runner):
        return 0.0

    cooldown_ticks = config.game.seconds_to_ticks(
        config.physics.obstacle_collision_cooldown
    )

    if cooldown_ticks == 0:
        return 0.0

    return _unsigned(
        max(0, entity.next_penalty_tick - tick),
        cooldown_ticks,
    )


# Own entity features
def _encode_own_state(
    observation: EntityObservation,
    config: Config,
    plan: PursuitPlan | None,
) -> list[float]:
    entity = observation.entity
    tick = observation.tick

    scale = _horizontal_speed_scale(config)
    next_vx = get_effective_speed(entity, tick, config.physics)
    modifier = _penalty_fraction(entity, tick, config)
    if isinstance(entity, Ghost):
        status = 0.0
        if plan:
            next_vx = plan.next_vx
            modifier = _signed(plan.desired_vx, scale)
            status = _unsigned(plan.reverse_room, config.world.generation_lookahead)
    else:
        status = float(entity.alive)

    return [
        # 0: Normalized vertical position.
        _unsigned(
            entity.y,
            observation.world_height,
        ),

        # 1: Effective horizontal speed for the next tick.
        _signed(next_vx, scale),

        # 2: Actual horizontal velocity from the previous tick.
        _signed(entity.velocity.x, scale),

        # 3: Actual vertical velocity.
        _signed(
            entity.velocity.y,
            _vertical_speed_scale(config),
        ),

        # 4: Remaining apple boost.
        _boost_fraction(entity, tick, config),

        # 5: Runner penalty duration or ghost requested signed velocity.
        modifier,

        # 6: Runner cooldown. The encoder sets this to the selected slot for a ghost.
        _cooldown_fraction(entity, tick, config),

        # 7: Remaining match duration.
        _unsigned(
            observation.remaining_seconds,
            config.game.match_duration_seconds,
        ),

        # 8: Runner alive flag or available ghost reverse distance.
        status,
    ]


# Opponent features
def _encode_opponent(
    observer: MovingEntity,
    opponent: MovingEntity | None,
    tick: int,
    config: Config,
    plan: PursuitPlan | None,
) -> list[float]:
    if opponent is None:
        return [0.0] * OPPONENT_FEATURES

    modifier = _penalty_fraction(opponent, tick, config)
    target_or_cooldown = _cooldown_fraction(opponent, tick, config)
    if isinstance(opponent, Ghost) and plan:
        modifier = _signed(plan.desired_vx, _horizontal_speed_scale(config))
        if plan.target_id is not None:
            target_or_cooldown = 1.0 if plan.target_id == observer.entity_id else -1.0

    return [
        # 0: Presence flag.
        1.0,

        # 1: Relative horizontal position.
        _signed(
            opponent.x - observer.x,
            config.world.generation_lookahead,
        ),

        # 2: Relative vertical position.
        _signed(
            opponent.y - observer.y,
            config.world.height,
        ),

        # 3: Current signed horizontal velocity, including active runner modifiers.
        _signed(
            get_effective_speed(
                opponent,
                tick,
                config.physics,
            ),
            _horizontal_speed_scale(config),
        ),

        # 4: Vertical velocity.
        _signed(
            opponent.velocity.y,
            _vertical_speed_scale(config),
        ),

        # 5: Remaining apple boost.
        _boost_fraction(opponent, tick, config),

        # 6: Runner penalty duration or ghost requested signed velocity.
        modifier,

        # 7: Runner cooldown or whether the ghost targets self (+1), other (-1), neither (0).
        target_or_cooldown,
    ]


def _encode_opponents(
    observation: EntityObservation,
    config: Config,
    plan: PursuitPlan | None,
) -> tuple[list[float], float]:
    observer = observation.entity

    slots: list[MovingEntity | None]

    if isinstance(observer, Ghost):
        # Encode first, then sort using physical features.
        # No entity ID or controller identity is included.
        candidates = [
            (
                observer.position.distance_to(
                    runner.position
                ),
                _encode_opponent(
                    observer,
                    runner,
                    observation.tick,
                    config,
                    plan,
                ),
                runner,
            )
            for runner in observation.other_runners
            if runner.alive
        ]

        candidates.sort(
            key=lambda item: (
                item[0],
                tuple(item[1]),
            )
        )

        encoded = [
            features
            for _, features, _ in candidates[:MAX_OPPONENTS]
        ]

        while len(encoded) < MAX_OPPONENTS:
            encoded.append(
                [0.0] * OPPONENT_FEATURES
            )

        target_slot = next(
            (1.0 if i == 0 else -1.0 for i, (_, _, runner) in enumerate(candidates)
             if plan and runner.entity_id == plan.target_id),
            0.0,
        )
        return [
            value
            for features in encoded
            for value in features
        ], target_slot

    else:
        other_runner = next(
            (
                runner
                for runner in observation.other_runners
                if runner.alive
            ),
            None,
        )

        # Runner slots preserve their semantic meaning
        # regardless of the environment configuration.
        slots = [
            observation.ghost,
            other_runner,
        ]

    return [
        value
        for opponent in slots
        for value in _encode_opponent(
            observer,
            opponent,
            observation.tick,
            config,
            plan,
        )
    ], 0.0


# Obstacle features
def upcoming_obstacles(observation: EntityObservation, config: Config):
    """Forward geometry in section order, including an intersecting section."""
    entity = observation.entity
    lookahead = config.world.generation_lookahead
    upcoming = [
        obstacle
        for obstacle in observation.obstacles
        if (
            obstacle.right >= entity.left
            and obstacle.left <= entity.x + lookahead
        )
    ]

    upcoming.sort(
        key=lambda obstacle: (
            obstacle.left,
            obstacle.top,
            obstacle.width,
            obstacle.height,
        )
    )

    return upcoming


def _encode_obstacles(
    observation: EntityObservation,
    config: Config,
) -> list[float]:
    entity = observation.entity

    lookahead = config.world.generation_lookahead

    upcoming = upcoming_obstacles(observation, config)
    features: list[float] = []

    for obstacle in upcoming[:MAX_OBSTACLES]:
        penalized = (
            isinstance(entity, Runner)
            and obstacle.entity_id
            in entity.penalized_obstacle_ids
        )

        features.extend([
            # 0: Presence flag.
            1.0,

            # 1: Relative horizontal position.
            _signed(
                obstacle.left - entity.x,
                lookahead,
            ),

            # 2: Normalized top position.
            _unsigned(
                obstacle.top,
                config.world.height,
            ),

            # 3: Normalized obstacle width.
            _unsigned(
                obstacle.width,
                config.world.obstacle_width_max,
            ),

            # 4: Normalized obstacle height.
            _unsigned(
                obstacle.height,
                config.world.height,
            ),

            # 5: Whether this runner has already
            # received a penalty from the obstacle.
            float(penalized),
        ])

    missing = (
        MAX_OBSTACLES
        - min(len(upcoming), MAX_OBSTACLES)
    )

    features.extend(
        [0.0] * missing * OBSTACLE_FEATURES
    )

    return features


# Apple features
def nearby_apples(observation: EntityObservation, config: Config):
    """Collectible candidates in encoder priority order."""
    entity = observation.entity
    lookahead = config.world.generation_lookahead
    nearby = [
        apple
        for apple in observation.apples
        if (
            not apple.consumed
            and apple.x + apple.radius >= (entity.x - lookahead if isinstance(entity, Ghost) else entity.left)
            and apple.x - apple.radius
            <= entity.x + lookahead
        )
    ]

    nearby.sort(
        key=lambda apple: (
            abs(apple.x - entity.x) if isinstance(entity, Ghost) else apple.x,
            apple.x, apple.y,
        )
    )

    return nearby


def _encode_apples(
    observation: EntityObservation,
    config: Config,
) -> list[float]:
    entity = observation.entity

    lookahead = config.world.generation_lookahead

    nearby = nearby_apples(observation, config)
    features: list[float] = []

    for apple in nearby[:MAX_APPLES]:
        features.extend([
            # 0: Presence flag.
            1.0,

            # 1: Relative horizontal position.
            _signed(
                apple.x - entity.x,
                lookahead,
            ),

            # 2: Relative vertical position.
            _signed(
                apple.y - entity.y,
                config.world.height,
            ),
        ])

    missing = (
        MAX_APPLES
        - min(len(nearby), MAX_APPLES)
    )

    features.extend(
        [0.0] * missing * APPLE_FEATURES
    )

    return features


# Public encoder
def encode_observation(
    observation: EntityObservation,
    config: Config = DEFAULT_CONFIG,
    *,
    pursuit: PursuitPlan | None = None,
) -> np.ndarray:
    """
    Convert a structured observation into a fixed-size array.

    Returns:
        Shape: OBSERVATION_SHAPE
        Dtype: float32
        Range: [-1, 1]
    """

    import numpy as np

    entity = observation.entity
    ghost = entity if isinstance(entity, Ghost) else observation.ghost
    runners = observation.other_runners
    if isinstance(entity, Runner) and entity.alive and not entity.escaped:
        runners = (*runners, entity)
    if pursuit is None and ghost and runners:
        pursuit = plan_pursuit(ghost, runners, observation.tick, config, observation.door)
    own = _encode_own_state(observation, config, pursuit)
    opponents, target_slot = _encode_opponents(observation, config, pursuit)
    if isinstance(entity, Ghost):
        own[6] = target_slot
    door = observation.door
    dx = door.x - entity.x if door else 0.0
    instant = observation.tick if observation.terminal_instant is None else observation.terminal_instant
    grace = (max(0, door.deadline_tick - instant) / observation.simulation_hz
             if door and door.unlocked(instant) else 0.0)
    seconds = observation.remaining_seconds
    duration = config.game.match_duration_seconds
    features = [
        *own,
        *opponents,
        *_encode_obstacles(observation, config),
        *_encode_apples(observation, config),
        float(config.escape.enabled), seconds / (seconds + 180), duration / (duration + 180),
        float(door is not None), dx / (abs(dx) + config.world.generation_lookahead),
        (door.y - entity.y) / observation.world_height if door else 0.0,
        door.height / observation.world_height if door else 0.0,
        float(bool(door and door.unlocked(instant))), grace / (grace + 8),
        float(observation.other_escaped),
        float(bool(door and entity.x >= door.x + (door.width if isinstance(entity, Ghost) else 0))),

    ]

    features.extend(geometry_features(observation, config, pursuit))
    result = np.asarray(
        features,
        dtype=np.float32,
    )

    if result.shape != OBSERVATION_SHAPE:
        raise RuntimeError(
            "Unexpected observation shape: "
            f"{result.shape}. "
            f"Expected {OBSERVATION_SHAPE}."
        )

    if not np.isfinite(result).all():
        raise RuntimeError(
            "Observation contains non-finite values."
        )

    return np.clip(
        result,
        OBSERVATION_LOW,
        OBSERVATION_HIGH,
    )
