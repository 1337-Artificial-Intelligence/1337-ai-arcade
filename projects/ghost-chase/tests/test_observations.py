"""Tests for fixed-size reinforcement learning observations."""

from dataclasses import replace

import numpy as np
import pytest

from src.config import DEFAULT_CONFIG

from src.environment import (
    Apple,
    GhostChaseEnvironment,
    Obstacle,
    SpeedModifier,
    Vector2,
)

from src.environment.observations import (
    APPLE_FEATURES,
    APPLE_OFFSET, ESCAPE_OFFSET,
    MAX_APPLES,
    MAX_OBSTACLES,
    OBSERVATION_SHAPE,
    OBSERVATION_SIZE,
    OBSTACLE_FEATURES,
    OBSTACLE_OFFSET,
    OPPONENT_FEATURES,
    OPPONENT_OFFSET,
    encode_observation,
)


CONFIG = DEFAULT_CONFIG


@pytest.fixture
def env():
    environment = GhostChaseEnvironment()

    environment.reset(seed=42)

    return environment


def encode(observation):
    return encode_observation(
        observation,
        CONFIG,
    )


def opponent_slot(
    encoded: np.ndarray,
    index: int,
) -> np.ndarray:
    start = (
        OPPONENT_OFFSET
        + index * OPPONENT_FEATURES
    )

    return encoded[
        start:start + OPPONENT_FEATURES
    ]


class TestObservationFormat:

    def test_observation_size(self):
        assert OBSERVATION_SIZE == 151
        assert OBSERVATION_SHAPE == (151,)

    @pytest.mark.parametrize(
        ("runner_count", "include_ghost"),
        [
            (1, False),
            (1, True),
            (2, False),
            (2, True),
        ],
    )
    def test_all_environment_configurations(
        self,
        runner_count,
        include_ghost,
    ):
        env = GhostChaseEnvironment(
            runner_count=runner_count,
            include_ghost=include_ghost,
        )

        env.reset(seed=42)

        for agent_id in env.active_entity_ids:
            observation = encode(
                env.get_observation(agent_id)
            )

            assert observation.shape == (151,)
            assert observation.dtype == np.float32

            assert np.isfinite(observation).all()

            assert np.all(observation >= -1.0)
            assert np.all(observation <= 1.0)

    def test_deterministic_encoding(self, env):
        structured = env.get_observation("runner_0")

        first = encode(structured)
        second = encode(structured)

        np.testing.assert_array_equal(
            first,
            second,
        )

    def test_arrays_are_independent(self, env):
        structured = env.get_observation("runner_0")

        first = encode(structured)
        second = encode(structured)

        first[:] = 0.0

        assert np.any(second != 0.0)


class TestOwnState:

    def test_normalized_vertical_position(self, env):
        structured = env.get_observation("runner_0")

        encoded = encode(structured)

        assert encoded[0] == pytest.approx(
            structured.entity.y
            / CONFIG.world.height
        )

    def test_initial_remaining_time(self, env):
        encoded = encode(
            env.get_observation("runner_0")
        )

        assert encoded[7] == 1.0

    def test_alive_flag(self, env):
        structured = env.get_observation("runner_0")

        assert encode(structured)[8] == 1.0

        dead = replace(
            structured.entity,
            alive=False,
            velocity=Vector2(),
        )

        observation = replace(
            structured,
            entity=dead,
        )

        encoded = encode(observation)

        assert encoded[8] == 0.0
        assert encoded[1] == 0.0

    def test_active_boost(self, env):
        observation = env.get_observation("runner_0")

        boosted = replace(
            observation.entity,
            boost=SpeedModifier(1.35, 150),
        )

        observation = replace(
            observation,
            entity=boosted,
        )

        assert encode(observation)[4] == 1.0

        observation = replace(
            observation,
            tick=75,
        )

        assert encode(observation)[4] == (
            pytest.approx(0.5)
        )

    def test_penalty_and_cooldown(self, env):
        observation = env.get_observation("runner_0")

        runner = replace(
            observation.entity,
            penalty=SpeedModifier(0.60, 90),
            next_penalty_tick=15,
        )

        observation = replace(
            observation,
            entity=runner,
        )

        encoded = encode(observation)

        assert encoded[5] == 1.0
        assert encoded[6] == 1.0

    def test_expired_modifiers_are_zero(self, env):
        observation = env.get_observation("runner_0")

        runner = replace(
            observation.entity,
            boost=SpeedModifier(1.35, 150),
            penalty=SpeedModifier(0.60, 90),
            next_penalty_tick=15,
        )

        observation = replace(
            observation,
            entity=runner,
            tick=200,
        )

        encoded = encode(observation)

        np.testing.assert_array_equal(
            encoded[4:7],
            np.zeros(3, dtype=np.float32),
        )


class TestOpponentFeatures:

    def test_runner_only_padding(self):
        env = GhostChaseEnvironment(
            runner_count=1,
            include_ghost=False,
        )

        env.reset(seed=42)

        encoded = encode(
            env.get_observation("runner_0")
        )

        assert not opponent_slot(encoded, 0).any()
        assert not opponent_slot(encoded, 1).any()

    def test_runner_with_ghost_and_competitor(self, env):
        encoded = encode(
            env.get_observation("runner_0")
        )

        ghost = opponent_slot(encoded, 0)
        runner = opponent_slot(encoded, 1)

        assert ghost[0] == 1.0
        assert runner[0] == 1.0

        # Ghost starts behind the runner.
        assert ghost[1] < 0.0

    def test_ghost_with_one_runner(self):
        env = GhostChaseEnvironment(
            runner_count=1,
            include_ghost=True,
        )

        env.reset(seed=42)

        encoded = encode(
            env.get_observation("ghost_0")
        )

        assert opponent_slot(encoded, 0)[0] == 1.0

        assert not opponent_slot(encoded, 1).any()

    def test_ghost_orders_runners_by_distance(self, env):
        observation = env.get_observation("ghost_0")

        ghost = observation.entity

        far = replace(
            observation.other_runners[0],
            position=Vector2(
                ghost.x + 500.0,
                ghost.y,
            ),
        )

        near = replace(
            observation.other_runners[1],
            position=Vector2(
                ghost.x + 100.0,
                ghost.y,
            ),
        )

        observation = replace(
            observation,
            other_runners=(far, near),
        )

        encoded = encode(observation)

        first = opponent_slot(encoded, 0)
        second = opponent_slot(encoded, 1)

        assert first[1] < second[1]

    def test_ghost_is_independent_of_runner_order(self, env):
        observation = env.get_observation("ghost_0")

        reordered = replace(
            observation,
            other_runners=tuple(
                reversed(observation.other_runners)
            ),
        )

        np.testing.assert_array_equal(
            encode(observation),
            encode(reordered),
        )

    def test_ghost_is_independent_of_runner_identity(self, env):
        observation = env.get_observation("ghost_0")

        renamed = replace(
            observation,
            other_runners=tuple(
                replace(
                    runner,
                    entity_id=f"renamed_{index}",
                )
                for index, runner in enumerate(
                    observation.other_runners
                )
            ),
        )

        np.testing.assert_array_equal(
            encode(observation),
            encode(renamed),
        )


class TestWorldFeatures:

    def test_obstacle_padding(self, env):
        observation = replace(
            env.get_observation("runner_0"),
            obstacles=(),
        )

        encoded = encode(observation)

        start = OBSTACLE_OFFSET

        end = (
            start
            + MAX_OBSTACLES * OBSTACLE_FEATURES
        )

        assert not encoded[start:end].any()

    def test_apple_padding(self, env):
        observation = replace(
            env.get_observation("runner_0"),
            apples=(),
        )

        encoded = encode(observation)

        assert not encoded[APPLE_OFFSET:ESCAPE_OFFSET].any()

    def test_obstacle_feature_limit(self, env):
        observation = env.get_observation("runner_0")

        obstacles = tuple(
            Obstacle(
                entity_id=f"obstacle_test_{index}",
                position=Vector2(
                    observation.entity.x
                    + 50.0 * (index + 1),
                    100.0,
                ),
                width=30.0,
                height=100.0,
            )
            for index in range(20)
        )

        observation = replace(
            observation,
            obstacles=obstacles,
        )

        encoded = encode(observation)

        assert encoded.shape == (151,)

        slots = encoded[
            OBSTACLE_OFFSET:APPLE_OFFSET
        ].reshape(
            MAX_OBSTACLES,
            OBSTACLE_FEATURES,
        )

        assert np.all(slots[:, 0] == 1.0)

    def test_penalized_obstacle_flag(self, env):
        observation = env.get_observation("runner_0")

        obstacle = Obstacle(
            entity_id="test_obstacle",
            position=Vector2(
                observation.entity.x + 50.0,
                100.0,
            ),
            width=30.0,
            height=100.0,
        )

        entity = replace(
            observation.entity,
            penalized_obstacle_ids=frozenset({
                obstacle.entity_id,
            }),
        )

        observation = replace(
            observation,
            entity=entity,
            obstacles=(obstacle,),
        )

        encoded = encode(observation)

        assert encoded[OBSTACLE_OFFSET] == 1.0

        assert encoded[
            OBSTACLE_OFFSET + 5
        ] == 1.0

    def test_consumed_apples_are_excluded(self, env):
        observation = env.get_observation("runner_0")

        apple = Apple(
            entity_id="test_apple",
            position=Vector2(
                observation.entity.x + 50.0,
                observation.entity.y,
            ),
            radius=10.0,
            consumed=True,
        )

        observation = replace(
            observation,
            apples=(apple,),
        )

        assert not encode(
            observation
        )[APPLE_OFFSET:ESCAPE_OFFSET].any()

    def test_apple_feature_limit(self, env):
        observation = env.get_observation("runner_0")

        apples = tuple(
            Apple(
                entity_id=f"apple_test_{index}",
                position=Vector2(
                    observation.entity.x
                    + 50.0 * (index + 1),
                    observation.entity.y,
                ),
                radius=10.0,
            )
            for index in range(20)
        )

        observation = replace(
            observation,
            apples=apples,
        )

        slots = encode(observation)[
            APPLE_OFFSET:ESCAPE_OFFSET
        ].reshape(
            MAX_APPLES,
            APPLE_FEATURES,
        )

        assert np.all(slots[:, 0] == 1.0)

    def test_obstacles_behind_runner_are_excluded(self, env):
        observation = env.get_observation("runner_0")

        obstacle = Obstacle(
            entity_id="passed_obstacle",
            position=Vector2(
                observation.entity.x - 200.0,
                100.0,
            ),
            width=30.0,
            height=100.0,
        )

        observation = replace(
            observation,
            obstacles=(obstacle,),
        )

        encoded = encode(observation)

        assert not encoded[
            OBSTACLE_OFFSET:APPLE_OFFSET
        ].any()