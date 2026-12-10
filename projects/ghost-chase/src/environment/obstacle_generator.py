"""Seeded procedural world generation for Ghost Chase."""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

from src.config import DEFAULT_CONFIG, Config, waypoints_connected

from .entities import Apple, Obstacle, Vector2


@dataclass(frozen=True, slots=True)
class Passage:
    """A vertical interval. Section passages contain valid runner centers."""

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
    """Generate one section at a time with a certified next fallback."""

    def __init__(self, config: Config = DEFAULT_CONFIG, seed: int | None = None):
        self.config = config
        self._rng = random.Random(seed)
        self._next_x = config.world.safe_spawn_distance
        self._section_index = 0
        self._previous = None
        self.finished = False
        self._orientation = self._rng.choice((-1, 1))
        self._fallback_budget = config.travel_budget(
            config.world.section_spacing_min
            - config.world.obstacle_width_max
            - 2 * config.physics.runner_radius
        )

    @property
    def next_x(self) -> float:
        return self._next_x

    @property
    def generated_sections(self) -> int:
        return self._section_index

    def _fallback(self, phase):
        w = self.config.world
        direction = {0: -1, 1: 1}.get(phase, 0) * self._orientation
        centers = self.config.fallback_centers(direction)
        return tuple(
            Passage(y - w.min_passage_height / 2, y + w.min_passage_height / 2)
            for y in centers
        )

    def _random_gaps(self):
        """Partition the full height into alternating positive obstacles and gaps."""
        w = self.config.world
        n = self._rng.randint(w.min_passages, w.max_passages)
        top, bottom = (self._rng.random() < w.boundary_probability for _ in range(2))
        blocks = n - 1 + top + bottom
        spare = w.height - n * w.min_passage_height - blocks * w.min_obstacle_height
        if spare < 0:
            return ()
        weights = [self._rng.expovariate(1) for _ in range(n + blocks)]
        scale = spare / sum(weights)
        extras = iter(t * scale for t in weights)
        y = w.min_obstacle_height + next(extras) if top else 0
        gaps = []
        for i in range(n):
            end = y + w.min_passage_height + next(extras)
            gaps.append(Passage(y, w.height if i == n - 1 and not bottom else end))
            if i < n - 1:
                y = end + w.min_obstacle_height + next(extras)
        return tuple(gaps)

    def _centers(self, gaps):
        inset = self.config.physics.runner_radius + self.config.world.runner_clearance
        return tuple(Passage(g.top + inset, g.bottom - inset) for g in gaps)

    def _disjoint(self, gaps, others):
        # Only the physical radius counts here. Planning margins are traversable.
        diameter = 2 * self.config.physics.runner_radius
        return all(
            min(a.bottom, b.bottom) - max(a.top, b.top) < diameter
            for a in gaps
            for b in others
        )

    def finish(self):
        """Seal the generated frontier, retaining every published section and RNG state."""
        self.finished = True

    def generate_section(self) -> ObstacleSection:
        if self.finished:
            raise RuntimeError("World generation ended at the exit approach.")
        c, rng = self.config, self._rng
        w, r = c.world, c.physics.runner_radius
        # Any window contains an adjacent phase 0/1 pair. Their physical gaps
        # must be disjoint even if the random sampler exhausts its attempts.
        period = w.stationary_window - 1
        phase = self._section_index % period
        fallback = self._fallback(phase)
        following = self._fallback((phase + 1) % period)
        next_centers = tuple(g.center for g in following)
        previous = self._previous
        if previous is None:
            sources = c.spawn_groups
            free = self._next_x - r - c.game.runner_spawn_x
        else:
            sources = (tuple(p.center for p in previous.passages),)
            free = self._next_x - previous.right - 2 * r
        budget = c.travel_budget(free)

        def valid(gaps):
            centers = tuple(g.center for g in gaps)
            if not centers or not all(
                waypoints_connected(src, centers, budget) for src in sources
            ):
                return False
            if not waypoints_connected(centers, next_centers, self._fallback_budget):
                return False
            if phase == 0:
                return self._disjoint(gaps, following)
            if phase == 1:
                # Restore raw gap bounds before checking physical clearance.
                inset = r + w.runner_clearance
                raw = [
                    Passage(p.top - inset, p.bottom + inset) for p in previous.passages
                ]
                return self._disjoint(gaps, raw)
            return True

        for _ in range(w.generation_attempts):
            if phase in (0, 1) and rng.random() < 0.5:
                # Perturb each anchor independently, including the outside walls.
                ends = []
                for gap in fallback:
                    shift = rng.uniform(-1, 1) * self._fallback_budget / 2
                    top = max(w.min_obstacle_height, gap.top + shift)
                    bottom = min(
                        w.height - w.min_obstacle_height,
                        top
                        + w.min_passage_height
                        + rng.uniform(0, self.config.layout_shift / 2),
                    )
                    if bottom - top < w.min_passage_height:
                        break
                    ends.append(Passage(top, bottom))
                if len(ends) != len(fallback) or any(
                    b.top - a.bottom < w.min_obstacle_height
                    for a, b in itertools.pairwise(ends)
                ):
                    continue
                gaps = tuple(ends)
            else:
                gaps = self._random_gaps()
            if valid(gaps):
                break
        else:
            gaps = fallback
            if not valid(gaps):
                raise ValueError("No certified fallback for obstacle section.")

        x = self._next_x
        width = rng.uniform(w.obstacle_width_min, w.obstacle_width_max)
        obstacles = []
        start = 0
        for end, following_start in [(g.top, g.bottom) for g in gaps] + [
            (w.height, w.height)
        ]:
            if end > start:
                obstacles.append(
                    Obstacle(
                        entity_id=f"obstacle_{self._section_index}_{len(obstacles)}",
                        position=Vector2(x, start),
                        width=width,
                        height=end - start,
                    )
                )
            start = following_start
        passages = self._centers(gaps)
        apples = ()
        if rng.random() < w.apple_probability:
            count = rng.randint(1, min(w.max_apples_per_section, len(passages)))
            selected = rng.sample(passages, len(passages))
            if rng.random() < w.apple_detour_probability:
                # Shuffling first keeps equally costly routes exchangeable.
                selected.sort(
                    key=lambda p: min(abs(p.center - y) for y in sources[0]),
                    reverse=True,
                )
            apples = tuple(
                Apple(
                    entity_id=f"apple_{self._section_index}_{i}",
                    position=Vector2(x + width / 2, p.center),
                    radius=c.physics.apple_radius,
                )
                for i, p in enumerate(selected[:count])
            )
        section = ObstacleSection(
            self._section_index, x, width, tuple(obstacles), passages, apples
        )
        self._section_index += 1
        self._next_x += rng.uniform(w.section_spacing_min, w.section_spacing_max)
        self._previous = section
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
            raise ValueError("Generation boundary must be finite.")

        sections: list[ObstacleSection] = []

        while not self.finished and self._next_x <= world_x:
            sections.append(self.generate_section())

        return tuple(sections)
