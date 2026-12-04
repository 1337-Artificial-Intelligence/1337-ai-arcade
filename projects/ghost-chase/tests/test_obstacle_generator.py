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
                    CONFIG.world.min_passage_height - 2*(CONFIG.physics.runner_radius+CONFIG.world.runner_clearance) - 1e-9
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

    def test_fallback_and_stationary_lanes(self):
        config = replace(CONFIG, world=replace(CONFIG.world, generation_attempts=0))
        self.check_sequence(config, 42, 500)

    @staticmethod
    def check_sequence(config, seed, count):
        generator = WorldGenerator(config, seed=seed)
        history = []
        center = config.world.height / 2
        half = config.game.runner_spawn_vertical_separation / 2
        sources = [[center], [center - half, center + half]]
        right = config.game.runner_spawn_x
        radius = config.physics.runner_radius
        for _ in range(count):
            section = generator.generate_section()
            free = section.x - right - radius
            seconds = free / (
                config.physics.runner_base_speed * config.physics.max_speed_multiplier
            )
            steps = int(seconds * config.game.agent_decision_hz) - 1
            budget = (
                steps
                * config.physics.runner_vertical_speed
                / config.game.agent_decision_hz
            )
            targets = [p.center for p in section.passages]
            for src in sources:
                assert all(min(abs(y - t) for t in targets) <= budget for y in src)
                assert all(min(abs(y - t) for y in src) <= budget for t in targets)
            sources = [targets]
            right = section.right + radius

            # Derive physical free space from rectangles, including the walls.
            edges = (
                [0]
                + [v for o in section.obstacles for v in (o.top, o.bottom)]
                + [config.world.height]
            )
            intervals = [
                (a + radius, b - radius)
                for a, b in zip(edges[::2], edges[1::2])
                if b - a >= 2 * radius
            ]
            assert len(intervals) == len(section.passages) >= 2
            for (a, b), p in zip(intervals, section.passages):
                assert p.top == pytest.approx(a + config.world.runner_clearance)
                assert p.bottom == pytest.approx(b - config.world.runner_clearance)
                assert b - a + 2 * radius >= config.world.min_passage_height - 1e-9
            for i, apple in enumerate(section.apples):
                assert apple.y in targets
                assert all(
                    apple.position.distance_to(b.position) > apple.radius + b.radius
                    for b in section.apples[:i]
                )
            history.append(intervals)
            if len(history) == config.world.stationary_window:
                common = history[0]
                for row in history[1:]:
                    common = [
                        (max(a, c), min(b, d))
                        for a, b in common
                        for c, d in row
                        if max(a, c) <= min(b, d)
                    ]
                assert not common
                history.pop(0)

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

        self.check_sequence(config, seed, 200)

    def test_layout_variety(self):
        sections = WorldGenerator(seed=19).generate_until(100_000)
        obstacles = [o for s in sections for o in s.obstacles]
        assert any(o.top == 0 for o in obstacles)
        assert any(o.bottom == CONFIG.world.height for o in obstacles)
        assert any(0 < o.top < o.bottom < CONFIG.world.height for o in obstacles)
        assert len({len(s.obstacles) for s in sections}) > 1
        assert len({s.passages for s in sections}) > 100
