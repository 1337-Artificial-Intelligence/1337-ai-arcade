"""Determinism tests for Ghost Chase."""

import random

import pytest

from src.config import (
    DEFAULT_CONFIG,
    Difficulty,
    create_config,
)

from src.environment import (
    Action,
    GhostChaseEnvironment,
)


def create_actions(
    env: GhostChaseEnvironment,
    rng: random.Random,
) -> dict[str, Action]:
    return {
        entity_id: Action(rng.randrange(len(Action)))
        for entity_id in env.active_entity_ids
    }


class TestDeterminism:

    def test_same_seed_same_initial_state(self) -> None:
        first = GhostChaseEnvironment()
        second = GhostChaseEnvironment()

        assert first.reset(seed=42) == (
            second.reset(seed=42)
        )

    def test_different_seed_different_world(self) -> None:
        first = GhostChaseEnvironment()
        second = GhostChaseEnvironment()

        first_state = first.reset(seed=42)
        second_state = second.reset(seed=1337)

        assert first_state.obstacles != (
            second_state.obstacles
        )

    def test_reset_reproduces_initial_state(self) -> None:
        env = GhostChaseEnvironment()

        initial = env.reset(seed=42)

        rng = random.Random(1337)

        for _ in range(300):
            if env.is_terminated():
                break

            env.step(create_actions(env, rng))

        assert env.reset(seed=42) == initial

    @pytest.mark.parametrize(
        ("runner_count", "include_ghost"),
        [
            (1, False),
            (1, True),
            (2, True),
        ],
    )
    def test_identical_action_sequences(
        self,
        runner_count: int,
        include_ghost: bool,
    ) -> None:
        first = GhostChaseEnvironment(
            runner_count=runner_count,
            include_ghost=include_ghost,
        )

        second = GhostChaseEnvironment(
            runner_count=runner_count,
            include_ghost=include_ghost,
        )

        first.reset(seed=42)
        second.reset(seed=42)

        rng = random.Random(1337)

        for _ in range(1000):
            if first.is_terminated():
                assert second.is_terminated()
                break

            actions = create_actions(first, rng)

            first_state, first_events = first.step(actions)

            second_state, second_events = second.step(
                actions,
            )

            assert first_state == second_state
            assert first_events == second_events

    def test_global_random_state_does_not_affect_world(
        self,
    ) -> None:
        first = GhostChaseEnvironment()
        second = GhostChaseEnvironment()

        saved_random_state = random.getstate()

        try:
            random.seed(1)

            first_state = first.reset(seed=42)

            for _ in range(1000):
                random.random()

            random.seed(9999)

            second_state = second.reset(seed=42)

            assert first_state == second_state

        finally:
            random.setstate(saved_random_state)

    def test_spawn_assignments_are_randomized(self) -> None:
        positions = set()

        env = GhostChaseEnvironment()

        for seed in range(30):
            state = env.reset(seed=seed)

            positions.add(
                tuple(
                    runner.y
                    for runner in state.runners
                )
            )

        assert len(positions) == 2

    def test_independent_environment_instances(self) -> None:
        first = GhostChaseEnvironment()
        second = GhostChaseEnvironment()

        first.reset(seed=42)

        initial_second = second.reset(seed=42)

        rng = random.Random(1337)

        for _ in range(100):
            first.step(create_actions(first, rng))

        assert second.state == initial_second

        assert first.state != second.state

    @pytest.mark.parametrize(
        "difficulty",
        list(Difficulty),
    )
    def test_determinism_across_difficulties(
        self,
        difficulty: Difficulty,
    ) -> None:
        config = create_config(difficulty)

        first = GhostChaseEnvironment(config)
        second = GhostChaseEnvironment(config)

        assert first.reset(seed=42) == (
            second.reset(seed=42)
        )

        rng = random.Random(2026)

        for _ in range(300):
            if first.is_terminated():
                assert second.is_terminated()
                break

            actions = create_actions(first, rng)

            assert first.step(actions) == (
                second.step(actions)
            )

    def test_complete_episode_determinism(self) -> None:
        first = GhostChaseEnvironment(
            DEFAULT_CONFIG,
            runner_count=1,
            include_ghost=False,
        )

        second = GhostChaseEnvironment(
            DEFAULT_CONFIG,
            runner_count=1,
            include_ghost=False,
        )

        first.reset(seed=1337)
        second.reset(seed=1337)

        rng = random.Random(42)

        while not first.is_terminated():
            actions = create_actions(first, rng)

            assert first.step(actions) == (
                second.step(actions)
            )

        assert second.is_terminated()

        assert first.get_result() == (
            second.get_result()
        )

        assert first.state.tick == (
            DEFAULT_CONFIG.game.match_duration_ticks
        )