"""Fixed-size numerical observations for reinforcement learning."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .physics import clamp, get_effective_speed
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
OBSERVATION_VERSION = 2

OWN_FEATURES = 9

MAX_OPPONENTS = 2
OPPONENT_FEATURES = 8

MAX_OBSTACLES = 6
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

OBSERVATION_SIZE = (
    APPLE_OFFSET
    + MAX_APPLES * APPLE_FEATURES
)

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
        return float(entity.recovering)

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
) -> list[float]:
    entity = observation.entity
    tick = observation.tick

    alive = (
        entity.alive
        if isinstance(entity, Runner)
        else True
    )

    speed = get_effective_speed(
        entity,
        tick,
        config.physics,
    )

    return [
        # 0: Normalized vertical position.
        _unsigned(
            entity.y,
            observation.world_height,
        ),

        # 1: Effective horizontal speed for the next tick.
        _unsigned(
            speed,
            _horizontal_speed_scale(config),
        ),

        # 2: Actual horizontal velocity from the previous tick.
        _signed(
            entity.velocity.x,
            _horizontal_speed_scale(config),
        ),

        # 3: Actual vertical velocity.
        _signed(
            entity.velocity.y,
            _vertical_speed_scale(config),
        ),

        # 4: Remaining apple boost.
        _boost_fraction(entity, tick, config),

        # 5: Remaining runner obstacle penalty or ghost recovery flag.
        _penalty_fraction(entity, tick, config),

        # 6: Remaining obstacle collision cooldown.
        _cooldown_fraction(entity, tick, config),

        # 7: Remaining match duration.
        _unsigned(
            observation.remaining_seconds,
            config.game.match_duration_seconds,
        ),

        # 8: Alive flag.
        float(alive),
    ]


# Opponent features
def _encode_opponent(
    observer: MovingEntity,
    opponent: MovingEntity | None,
    tick: int,
    config: Config,
) -> list[float]:
    if opponent is None:
        return [0.0] * OPPONENT_FEATURES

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

        # 3: Effective horizontal speed.
        _unsigned(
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

        # 6: Remaining runner obstacle penalty or ghost recovery flag.
        _penalty_fraction(opponent, tick, config),

        # 7: Remaining collision cooldown.
        _cooldown_fraction(opponent, tick, config),
    ]


def _encode_opponents(
    observation: EntityObservation,
    config: Config,
) -> list[float]:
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
                ),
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
            for _, features in candidates[:MAX_OPPONENTS]
        ]

        while len(encoded) < MAX_OPPONENTS:
            encoded.append(
                [0.0] * OPPONENT_FEATURES
            )

        return [
            value
            for features in encoded
            for value in features
        ]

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
        )
    ]


# Obstacle features
def _encode_obstacles(
    observation: EntityObservation,
    config: Config,
) -> list[float]:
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
def _encode_apples(
    observation: EntityObservation,
    config: Config,
) -> list[float]:
    entity = observation.entity

    lookahead = config.world.generation_lookahead

    nearby = [
        apple
        for apple in observation.apples
        if (
            not apple.consumed
            and apple.x + apple.radius >= entity.left
            and apple.x - apple.radius
            <= entity.x + lookahead
        )
    ]

    nearby.sort(
        key=lambda apple: (
            apple.x,
            apple.y,
        )
    )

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
) -> np.ndarray:
    """
    Convert a structured observation into a fixed-size array.

    Returns:
        Shape: (79,)
        Dtype: float32
        Range: [-1, 1]
    """

    import numpy as np

    features = [
        *_encode_own_state(observation, config),
        *_encode_opponents(observation, config),
        *_encode_obstacles(observation, config),
        *_encode_apples(observation, config),
    ]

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
