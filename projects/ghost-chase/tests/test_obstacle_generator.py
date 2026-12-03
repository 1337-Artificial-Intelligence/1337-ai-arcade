"""Tests for deterministic procedural world generation."""

from dataclasses import replace

import pytest

from src.config import (
    DEFAULT_CONFIG,
    Difficulty,
    create_config,
)

from src.environment import (
    WorldGenerator,
    circle_overlaps_obstacle,
)


CONFIG = DEFAULT_CONFIG


class TestWorldGenerator:

    def test_initial_generator_state(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        assert generator.generated_sections == 0

        assert generator.next_x == (
            CONFIG.world.safe_spawn_distance
        )

    def test_first_section_position(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        section = generator.generate_section()

        assert section.index == 0
        assert section.x == CONFIG.world.safe_spawn_distance

        assert generator.generated_sections == 1

    def test_section_spacing(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        previous = generator.generate_section()

        for _ in range(100):
            current = generator.generate_section()

            spacing = current.x - previous.x

            assert (
                CONFIG.world.section_spacing_min - 1e-9
                <= spacing
                <= CONFIG.world.section_spacing_max + 1e-9
            )

            assert current.x > previous.right

            previous = current

    def test_obstacle_width(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        for _ in range(100):
            section = generator.generate_section()

            assert (
                CONFIG.world.obstacle_width_min
                <= section.width
                <= CONFIG.world.obstacle_width_max
            )

            for obstacle in section.obstacles:
                assert obstacle.width == section.width
                assert obstacle.x == section.x

    def test_obstacles_inside_world(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        for _ in range(100):
            section = generator.generate_section()

            for obstacle in section.obstacles:
                assert obstacle.top >= 0.0

                assert obstacle.bottom <= (
                    CONFIG.world.height + 1e-9
                )

                assert obstacle.height >= (
                    CONFIG.world.min_obstacle_height - 1e-9
                )

    def test_minimum_number_of_passages(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        for _ in range(100):
            section = generator.generate_section()

            assert (
                CONFIG.world.min_passages
                <= len(section.passages)
                <= CONFIG.world.max_passages
            )

    def test_passage_height(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        for _ in range(100):
            section = generator.generate_section()

            for passage in section.passages:
                assert passage.height >= (
                    CONFIG.world.min_passage_height - 1e-9
                )

                assert passage.height > (
                    CONFIG.physics.runner_radius * 2.0
                )

    def test_obstacles_do_not_overlap(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        for _ in range(100):
            section = generator.generate_section()

            obstacles = sorted(
                section.obstacles,
                key=lambda obstacle: obstacle.top,
            )

            for first, second in zip(
                obstacles,
                obstacles[1:],
            ):
                assert first.bottom <= second.top

    def test_safe_corridors_remain_open(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        guaranteed = generator.guaranteed_passages

        for _ in range(500):
            section = generator.generate_section()

            for corridor in guaranteed:
                assert any(
                    passage.top <= corridor.top + 1e-9
                    and passage.bottom >= corridor.bottom - 1e-9
                    for passage in section.passages
                )

    def test_apples_do_not_overlap_obstacles(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        for _ in range(500):
            section = generator.generate_section()

            for apple in section.apples:
                assert all(
                    not circle_overlaps_obstacle(
                        apple.position,
                        apple.radius,
                        obstacle,
                    )
                    for obstacle in section.obstacles
                )

    def test_apples_inside_world(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        for _ in range(100):
            section = generator.generate_section()

            for apple in section.apples:
                assert apple.y - apple.radius >= 0.0

                assert apple.y + apple.radius <= (
                    CONFIG.world.height
                )

    def test_maximum_apples_per_section(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        for _ in range(100):
            section = generator.generate_section()

            assert len(section.apples) <= (
                CONFIG.world.max_apples_per_section
            )

    def test_zero_apple_probability(self) -> None:
        config = replace(
            CONFIG,
            world=replace(
                CONFIG.world,
                apple_probability=0.0,
            ),
        )

        generator = WorldGenerator(config, seed=42)

        for _ in range(100):
            assert generator.generate_section().apples == ()

    def test_full_apple_probability(self) -> None:
        config = replace(
            CONFIG,
            world=replace(
                CONFIG.world,
                apple_probability=1.0,
            ),
        )

        generator = WorldGenerator(config, seed=42)

        for _ in range(100):
            assert generator.generate_section().apples

    def test_unique_entity_ids(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        seen_ids = set()

        for _ in range(1000):
            section = generator.generate_section()

            for entity in (
                *section.obstacles,
                *section.apples,
            ):
                assert entity.entity_id not in seen_ids

                seen_ids.add(entity.entity_id)

    def test_generate_until(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        sections = generator.generate_until(3000.0)

        assert sections

        assert all(
            section.x <= 3000.0
            for section in sections
        )

        assert generator.next_x > 3000.0

    def test_generate_until_does_not_duplicate_sections(
        self,
    ) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        first = generator.generate_until(3000.0)
        second = generator.generate_until(3000.0)

        assert first
        assert second == ()

    def test_incremental_generation(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        first = generator.generate_until(3000.0)
        second = generator.generate_until(6000.0)

        assert first
        assert second

        assert second[0].index == (
            first[-1].index + 1
        )

    def test_generation_chunk_size_independence(self) -> None:
        first = WorldGenerator(CONFIG, seed=42)
        second = WorldGenerator(CONFIG, seed=42)

        incremental = (
            first.generate_until(3000.0)
            + first.generate_until(6000.0)
        )

        complete = second.generate_until(6000.0)

        assert incremental == complete

    def test_generation_before_safe_spawn(self) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        assert generator.generate_until(
            CONFIG.world.safe_spawn_distance - 1.0
        ) == ()

    def test_same_seed_same_world(self) -> None:
        first = WorldGenerator(CONFIG, seed=1337)
        second = WorldGenerator(CONFIG, seed=1337)

        assert first.generate_until(10_000.0) == (
            second.generate_until(10_000.0)
        )

    def test_different_seeds_different_worlds(self) -> None:
        first = WorldGenerator(CONFIG, seed=42)
        second = WorldGenerator(CONFIG, seed=1337)

        assert first.generate_until(10_000.0) != (
            second.generate_until(10_000.0)
        )

    @pytest.mark.parametrize(
        "boundary",
        [float("nan"), float("inf"), float("-inf")],
    )
    def test_invalid_generation_boundary(
        self,
        boundary: float,
    ) -> None:
        generator = WorldGenerator(CONFIG, seed=42)

        with pytest.raises(ValueError):
            generator.generate_until(boundary)

    @pytest.mark.parametrize(
        "difficulty",
        list(Difficulty),
    )
    @pytest.mark.parametrize(
        "seed",
        range(10),
    )
    def test_large_generation_sample(
        self,
        difficulty: Difficulty,
        seed: int,
    ) -> None:
        config = create_config(difficulty)

        generator = WorldGenerator(
            config,
            seed=seed,
        )

        for _ in range(200):
            section = generator.generate_section()

            assert len(section.passages) >= 2

            for passage in section.passages:
                assert passage.height >= (
                    config.world.min_passage_height - 1e-9
                )

            for corridor in generator.guaranteed_passages:
                assert any(
                    passage.top <= corridor.top + 1e-9
                    and passage.bottom >= corridor.bottom - 1e-9
                    for passage in section.passages
                )

            for apple in section.apples:
                assert all(
                    not circle_overlaps_obstacle(
                        apple.position,
                        apple.radius,
                        obstacle,
                    )
                    for obstacle in section.obstacles
                )
