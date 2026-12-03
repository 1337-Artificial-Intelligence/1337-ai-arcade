"""Seeded procedural world generation for Ghost Chase."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from src.config import Config, DEFAULT_CONFIG

from .entities import Apple, Obstacle, Vector2


@dataclass(frozen=True, slots=True)
class Passage:
    """A vertically navigable interval within a section."""

    top: float
    bottom: float

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def center(self) -> float:
        return (self.top + self.bottom) / 2.0


@dataclass(frozen=True, slots=True)
class ObstacleSection:
    """One procedurally generated horizontal world section."""

    index: int

    x: float
    width: float

    obstacles: tuple[Obstacle, ...]
    passages: tuple[Passage, ...]
    apples: tuple[Apple, ...]

    @property
    def right(self) -> float:
        return self.x + self.width


class WorldGenerator:
    """
    Incrementally generate deterministic world sections.

    Randomness is isolated from the simulation's other
    random decisions.

    Guaranteed corridors remain open across every section.
    Individual obstacles vary within the separating bands.
    """

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
        seed: int | None = None,
    ) -> None:
        self.config = config

        self._rng = random.Random(seed)

        self._next_x = config.world.safe_spawn_distance
        self._section_index = 0

        (
            self._guaranteed_passages,
            self._obstacle_bands,
        ) = self._create_layout()

    @property
    def next_x(self) -> float:
        return self._next_x

    @property
    def generated_sections(self) -> int:
        return self._section_index

    @property
    def guaranteed_passages(self) -> tuple[Passage, ...]:
        return self._guaranteed_passages

    def _create_layout(
        self,
    ) -> tuple[
        tuple[Passage, ...],
        tuple[Passage, ...],
    ]:
        """
        Create persistent safe corridors and obstacle bands.

        Every generated obstacle must remain inside one
        of the separating bands.
        """

        world = self.config.world

        passage_count = self._rng.randint(
            world.min_passages,
            world.max_passages,
        )

        band_count = passage_count - 1

        required_height = (
            passage_count * world.min_passage_height
            + band_count * world.min_obstacle_height
        )

        spare_height = max(
            0.0,
            world.height - required_height,
        )

        passage_height = (
            world.min_passage_height
            + spare_height * 0.5 / passage_count
        )

        band_height = (
            world.min_obstacle_height
            + spare_height * 0.5 / band_count
        )

        passages: list[Passage] = []
        bands: list[Passage] = []

        cursor = 0.0

        for index in range(passage_count):
            passage_top = cursor

            if index == passage_count - 1:
                passage_bottom = world.height
            else:
                passage_bottom = cursor + passage_height

            passages.append(
                Passage(
                    top=passage_top,
                    bottom=passage_bottom,
                )
            )

            cursor = passage_bottom

            if index < band_count:
                band = Passage(
                    top=cursor,
                    bottom=cursor + band_height,
                )

                bands.append(band)
                cursor = band.bottom

        return tuple(passages), tuple(bands)

    def _generate_obstacles(
        self,
        section_x: float,
        section_width: float,
    ) -> tuple[Obstacle, ...]:
        """Generate rectangular obstacles inside reserved bands."""

        world = self.config.world

        obstacles: list[Obstacle] = []

        for index, band in enumerate(self._obstacle_bands):
            height = self._rng.uniform(
                world.min_obstacle_height,
                band.height,
            )

            y = self._rng.uniform(
                band.top,
                max(band.top, band.bottom - height),
            )

            obstacles.append(
                Obstacle(
                    entity_id=(
                        f"obstacle_{self._section_index}_{index}"
                    ),
                    position=Vector2(section_x, y),
                    width=section_width,
                    height=height,
                )
            )

        return tuple(obstacles)

    def _extract_passages(
        self,
        obstacles: tuple[Obstacle, ...],
    ) -> tuple[Passage, ...]:
        """Find the actual open intervals between obstacles."""

        passages: list[Passage] = []

        cursor = 0.0

        for obstacle in sorted(
            obstacles,
            key=lambda item: item.top,
        ):
            if obstacle.top > cursor:
                passages.append(
                    Passage(
                        top=cursor,
                        bottom=obstacle.top,
                    )
                )

            cursor = obstacle.bottom

        if cursor < self.config.world.height:
            passages.append(
                Passage(
                    top=cursor,
                    bottom=self.config.world.height,
                )
            )

        return tuple(passages)

    def _generate_apples(
        self,
        section_x: float,
        section_width: float,
        passages: tuple[Passage, ...],
    ) -> tuple[Apple, ...]:
        """Place apples inside passages with obstacle clearance."""

        world = self.config.world
        radius = self.config.physics.apple_radius

        if self._rng.random() >= world.apple_probability:
            return ()

        clearance = (
            radius + world.apple_obstacle_clearance
        )

        eligible = [
            passage
            for passage in passages
            if passage.height >= clearance * 2.0
        ]

        if not eligible:
            return ()

        count = self._rng.randint(
            1,
            min(
                world.max_apples_per_section,
                len(eligible),
            ),
        )

        selected = self._rng.sample(
            eligible,
            k=count,
        )

        apples: list[Apple] = []

        for index, passage in enumerate(selected):
            y = self._rng.uniform(
                passage.top + clearance,
                passage.bottom - clearance,
            )

            apples.append(
                Apple(
                    entity_id=(
                        f"apple_{self._section_index}_{index}"
                    ),
                    position=Vector2(
                        section_x + section_width / 2.0,
                        y,
                    ),
                    radius=radius,
                )
            )

        return tuple(apples)

    def generate_section(self) -> ObstacleSection:
        """Generate the next world section."""

        world = self.config.world

        section_x = self._next_x

        width = self._rng.uniform(
            world.obstacle_width_min,
            world.obstacle_width_max,
        )

        obstacles = self._generate_obstacles(
            section_x,
            width,
        )

        passages = self._extract_passages(obstacles)

        apples = self._generate_apples(
            section_x,
            width,
            passages,
        )

        section = ObstacleSection(
            index=self._section_index,
            x=section_x,
            width=width,
            obstacles=obstacles,
            passages=passages,
            apples=apples,
        )

        spacing = self._rng.uniform(
            world.section_spacing_min,
            world.section_spacing_max,
        )

        self._next_x += spacing
        self._section_index += 1

        return section

    def generate_until(
        self,
        world_x: float,
    ) -> tuple[ObstacleSection, ...]:
        """
        Generate all missing sections up to world_x.

        Previously generated sections are never returned again.
        """

        if not math.isfinite(world_x):
            raise ValueError(
                "Generation boundary must be finite."
            )

        sections: list[ObstacleSection] = []

        while self._next_x <= world_x:
            sections.append(self.generate_section())

        return tuple(sections)
