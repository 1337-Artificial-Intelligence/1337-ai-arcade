"""Core deterministic simulation environment for Ghost Chase."""

from __future__ import annotations

import math
import operator
import random

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from src.config import Config, DEFAULT_CONFIG

from .entities import (
    Action,
    Apple,
    GameResult,
    GameState,
    Ghost,
    MovingEntity,
    Obstacle,
    Runner,
    TerminationReason,
    Vector2,
)

from .obstacle_generator import WorldGenerator

from .physics import (
    PursuitPlan,
    advance_entity,
    apple_contact_time,
    capture_contact_time,
    consume_apple,
    interpolate_position,
    obstacle_contact_time,
    plan_pursuit,
    prune_obstacle_history,
    try_apply_obstacle_penalty,
)


CONTACT_TIME_TOLERANCE = 1e-9


# ============================================================
# Simulation events
# ============================================================


@dataclass(frozen=True, slots=True)
class ContactEvent:
    """A gameplay contact occurring within a simulation tick."""

    entity_id: str
    object_id: str

    # Normalized contact time within the simulation tick.
    fraction: float


@dataclass(frozen=True, slots=True)
class ModifierExpired:
    """A speed modifier reaching its expiry tick."""

    entity_id: str
    modifier: Literal["boost", "penalty"]


@dataclass(frozen=True, slots=True)
class StepEvents:
    """Gameplay events produced by one simulation step."""

    tick: int

    collected_apples: tuple[ContactEvent, ...] = ()
    obstacle_collisions: tuple[ContactEvent, ...] = ()
    captures: tuple[ContactEvent, ...] = ()

    expired_modifiers: tuple[ModifierExpired, ...] = ()
    ghost_vx: float = 0.0
    overtakes: tuple[ContactEvent, ...] = ()
    runners_passing_ghost: tuple[ContactEvent, ...] = ()

    @property
    def runners_overtaken(self) -> int:
        return len(self.overtakes)

    @property
    def captured_runner_ids(self) -> tuple[str, ...]:
        return tuple(
            event.object_id
            for event in self.captures
        )

    @property
    def capture_fraction(self) -> float | None:
        if not self.captures:
            return None

        return min(
            event.fraction
            for event in self.captures
        )


# ============================================================
# Structured observation
# ============================================================


@dataclass(frozen=True, slots=True)
class EntityObservation:
    """
    Controller-independent structured observation.

    M07 will convert this structure into fixed-size,
    normalized numerical observations.
    """

    entity: MovingEntity

    other_runners: tuple[Runner, ...]
    ghost: Ghost | None

    obstacles: tuple[Obstacle, ...]
    apples: tuple[Apple, ...]

    tick: int
    simulation_hz: int

    world_height: float
    remaining_seconds: float

    @property
    def elapsed_seconds(self) -> float:
        return self.tick / self.simulation_hz


# ============================================================
# Environment
# ============================================================


class GhostChaseEnvironment:
    """
    Shared simulation environment for gameplay and training.

    Supported configurations:

        - One runner, no ghost.
        - One runner, one ghost.
        - Two runners, one ghost.
        - Two runners, no ghost (optional pretraining).

    Every call to step() advances exactly one simulation tick.
    """

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
        *,
        runner_count: int = 2,
        include_ghost: bool = True,
    ) -> None:
        if type(runner_count) is not int or runner_count not in (1, 2):
            raise ValueError(
                "runner_count must be either 1 or 2."
            )

        if type(include_ghost) is not bool:
            raise TypeError(
                "include_ghost must be a boolean."
            )

        self.config = config
        self.runner_count = runner_count
        self.include_ghost = include_ghost

        self._state: GameState | None = None
        self._planned_state: GameState | None = None
        self._pursuit: PursuitPlan | None = None

        self._generator: WorldGenerator | None = None

        # Independent RNG for gameplay decisions such as
        # simultaneous apple collection.
        self._rng = random.Random()

    # ========================================================
    # Public state interface
    # ========================================================

    @property
    def state(self) -> GameState:
        return self.get_state()

    @property
    def pursuit(self) -> PursuitPlan | None:
        """One plan per immutable snapshot, shared by all RL views and the next step."""
        state = self.get_state()
        if state is not self._planned_state:
            self._pursuit = (
                plan_pursuit(state.ghost, state.runners, state.tick, self.config)
                if state.ghost and any(r.alive for r in state.runners) else None
            )
            self._planned_state = state
        return self._pursuit

    @property
    def active_entity_ids(self) -> tuple[str, ...]:
        state = self.get_state()

        if state.is_finished:
            return ()

        ids = [
            runner.entity_id
            for runner in state.active_runners
        ]

        if state.ghost is not None:
            ids.append(state.ghost.entity_id)

        return tuple(ids)

    def get_state(self) -> GameState:
        """Return the current immutable simulation state."""

        if self._state is None:
            raise RuntimeError(
                "Environment has not been reset."
            )

        return self._state

    def get_result(self) -> GameResult | None:
        return self.get_state().result

    def is_terminated(self) -> bool:
        return self.get_state().is_finished

    # ========================================================
    # Initialization
    # ========================================================

    def _create_runners(self) -> tuple[Runner, ...]:
        game = self.config.game
        physics = self.config.physics

        center_y = self.config.world.height / 2.0

        if self.runner_count == 1:
            positions = [center_y]
        else:
            separation = (
                game.runner_spawn_vertical_separation / 2.0
            )

            positions = [
                center_y - separation,
                center_y + separation,
            ]

            # Randomize runner slots without changing their
            # physical properties or initial horizontal gap.
            self._rng.shuffle(positions)

        runners = []

        for index, y in enumerate(positions):
            runners.append(
                Runner(
                    entity_id=f"runner_{index}",
                    position=Vector2(
                        game.runner_spawn_x,
                        y,
                    ),
                    velocity=Vector2(
                        physics.runner_base_speed,
                        0.0,
                    ),
                    radius=physics.runner_radius,
                    base_speed=physics.runner_base_speed,
                    vertical_speed=physics.runner_vertical_speed,
                )
            )

        return tuple(runners)

    def _create_ghost(self) -> Ghost | None:
        if not self.include_ghost:
            return None

        game = self.config.game
        physics = self.config.physics

        return Ghost(
            entity_id="ghost_0",
            position=Vector2(
                game.ghost_spawn_x,
                self.config.world.height / 2.0,
            ),
            velocity=Vector2(
                physics.ghost_base_speed,
                0.0,
            ),
            radius=physics.ghost_radius,
            base_speed=physics.ghost_base_speed,
            vertical_speed=physics.ghost_vertical_speed,
            capture_radius=physics.ghost_capture_radius,
        )

    def reset(
        self,
        seed: int | None = None,
    ) -> GameState:
        """
        Reset the environment and generate the initial world.

        Providing the same seed reproduces the same world,
        spawn assignment and random gameplay decisions.
        """

        seed_rng = random.Random(seed)

        world_seed = seed_rng.getrandbits(64)
        gameplay_seed = seed_rng.getrandbits(64)

        self._generator = WorldGenerator(
            self.config,
            seed=world_seed,
        )

        self._rng = random.Random(gameplay_seed)

        runners = self._create_runners()
        ghost = self._create_ghost()

        entities: tuple[MovingEntity, ...] = runners

        if ghost is not None:
            entities = (*entities, ghost)

        obstacles, apples = self._extend_world(
            (),
            (),
            entities,
        )

        self._state = GameState(
            runners=runners,
            ghost=ghost,
            obstacles=obstacles,
            apples=apples,
            simulation_hz=self.config.game.simulation_hz,
            tick=0,
            result=None,
        )

        return self._state

    # ========================================================
    # World management
    # ========================================================

    def _extend_world(
        self,
        obstacles: tuple[Obstacle, ...],
        apples: tuple[Apple, ...],
        entities: tuple[MovingEntity, ...],
    ) -> tuple[
        tuple[Obstacle, ...],
        tuple[Apple, ...],
    ]:
        """Generate world objects ahead of the leading entity."""

        if self._generator is None:
            raise RuntimeError(
                "World generator has not been initialized."
            )

        leading_x = max(
            entity.right
            for entity in entities
        )

        generation_limit = (
            leading_x
            + self.config.world.generation_lookahead
        )

        sections = self._generator.generate_until(
            generation_limit,
        )

        if not sections:
            return obstacles, apples

        new_obstacles = tuple(
            obstacle
            for section in sections
            for obstacle in section.obstacles
        )

        new_apples = tuple(
            apple
            for section in sections
            for apple in section.apples
        )

        return (
            obstacles + new_obstacles,
            apples + new_apples,
        )

    def _cleanup_world(
        self,
        runners: tuple[Runner, ...],
        ghost: Ghost | None,
        obstacles: tuple[Obstacle, ...],
        apples: tuple[Apple, ...],
    ) -> tuple[
        tuple[Runner, ...],
        tuple[Obstacle, ...],
        tuple[Apple, ...],
    ]:
        """
        Remove objects behind every active entity.

        A past cleanup limit is below both the trailing runner's reverse
        buffer and the ghost's left edge. Physics enforces that floor on
        each reverse step. Runners advance monotonically, so removed
        geometry can never be reached again.
        """

        active: tuple[MovingEntity, ...] = tuple(
            runner
            for runner in runners
            if runner.alive
        )

        if ghost is not None:
            active = (*active, ghost)

        if not active:
            return runners, obstacles, apples

        trailing_x = min(
            entity.left
            for entity in active
        )

        cleanup_limit = (
            trailing_x
            - self.config.world.cleanup_distance
        )

        remaining_obstacles = tuple(
            obstacle
            for obstacle in obstacles
            if obstacle.right >= cleanup_limit
        )

        remaining_apples = tuple(
            apple
            for apple in apples
            if (
                not apple.consumed
                and apple.x + apple.radius >= cleanup_limit
            )
        )

        active_obstacle_ids = frozenset(
            obstacle.entity_id
            for obstacle in remaining_obstacles
        )

        updated_runners = tuple(
            prune_obstacle_history(
                runner,
                active_obstacle_ids,
            )
            for runner in runners
        )

        return (
            updated_runners,
            remaining_obstacles,
            remaining_apples,
        )

    # ========================================================
    # Action validation
    # ========================================================

    def _validate_actions(
        self,
        actions: Mapping[str, Action | int],
    ) -> dict[str, Action]:
        """
        Validate all actions before modifying simulation state.

        Integer actions are accepted for future Gymnasium
        and PettingZoo compatibility.
        """

        if not isinstance(actions, Mapping):
            raise TypeError(
                "Actions must be a mapping from entity IDs "
                "to movement actions."
            )

        expected = set(self.active_entity_ids)
        provided = set(actions)

        missing = expected - provided
        unexpected = provided - expected

        if missing or unexpected:
            raise ValueError(
                "Invalid action mapping. "
                f"Missing: {sorted(missing)}. "
                f"Unexpected: {sorted(unexpected, key=str)}."
            )

        validated: dict[str, Action] = {}

        for entity_id in sorted(expected):
            value = actions[entity_id]

            if isinstance(value, bool):
                raise ValueError(
                    "Boolean actions are not permitted."
                )

            try:
                action = Action(
                    operator.index(value)
                )

            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid action for {entity_id}: {value!r}"
                ) from exc

            validated[entity_id] = action

        return validated

    # ========================================================
    # Capture detection
    # ========================================================

    def _find_captures(
        self,
        previous_ghost: Ghost | None,
        current_ghost: Ghost | None,
        previous_runners: tuple[Runner, ...],
        current_runners: tuple[Runner, ...],
    ) -> tuple[ContactEvent, ...]:
        """Find the first capture and genuinely simultaneous captures."""

        if previous_ghost is None or current_ghost is None:
            return ()

        contacts: list[ContactEvent] = []

        for previous, current in zip(
            previous_runners,
            current_runners,
            strict=True,
        ):
            fraction = capture_contact_time(
                previous_ghost,
                current_ghost,
                previous,
                current,
            )

            if fraction is not None:
                contacts.append(
                    ContactEvent(
                        entity_id=previous_ghost.entity_id,
                        object_id=previous.entity_id,
                        fraction=fraction,
                    )
                )

        if not contacts:
            return ()

        contacts.sort(
            key=lambda event: (
                event.fraction,
                event.object_id,
            )
        )

        first_fraction = contacts[0].fraction

        return tuple(
            event
            for event in contacts
            if math.isclose(
                event.fraction,
                first_fraction,
                rel_tol=0.0,
                abs_tol=CONTACT_TIME_TOLERANCE,
            )
        )

    @staticmethod
    def _before_capture(
        fraction: float,
        capture_fraction: float | None,
    ) -> bool:
        """
        Determine whether an interaction happens before capture.

        Capture takes precedence over other interactions
        occurring at the same contact time.
        """

        if capture_fraction is None:
            return True

        return (
            fraction
            < capture_fraction - CONTACT_TIME_TOLERANCE
        )

    # ========================================================
    # Obstacle collision resolution
    # ========================================================

    def _resolve_obstacle_collisions(
        self,
        previous_runners: tuple[Runner, ...],
        updated_entities: dict[str, MovingEntity],
        obstacles: tuple[Obstacle, ...],
        next_tick: int,
        capture_fraction: float | None,
    ) -> tuple[ContactEvent, ...]:
        """Apply eligible obstacle penalties in contact-time order."""

        contacts: list[tuple[float, str, Obstacle]] = []

        for previous in previous_runners:
            current = updated_entities[
                previous.entity_id
            ]

            left, right = previous.left, current.right
            for obstacle in obstacles:
                if obstacle.left > right or obstacle.right < left:
                    continue
                if (
                    obstacle.entity_id
                    in previous.penalized_obstacle_ids
                ):
                    continue

                fraction = obstacle_contact_time(
                    previous,
                    current,
                    obstacle,
                )

                if fraction is None:
                    continue

                if not self._before_capture(
                    fraction,
                    capture_fraction,
                ):
                    continue

                contacts.append(
                    (
                        fraction,
                        previous.entity_id,
                        obstacle,
                    )
                )

        contacts.sort(
            key=lambda item: (
                item[0],
                item[1],
                item[2].entity_id,
            )
        )

        events: list[ContactEvent] = []

        for fraction, entity_id, obstacle in contacts:
            entity = updated_entities[entity_id]

            updated, applied = try_apply_obstacle_penalty(
                entity,
                obstacle,
                effective_tick=next_tick,
                config=self.config,
            )

            if not applied:
                continue

            updated_entities[entity_id] = updated

            events.append(
                ContactEvent(
                    entity_id=entity_id,
                    object_id=obstacle.entity_id,
                    fraction=fraction,
                )
            )

        return tuple(events)

    # ========================================================
    # Apple collection resolution
    # ========================================================

    def _resolve_apple_collection(
        self,
        previous_entities: tuple[MovingEntity, ...],
        updated_entities: dict[str, MovingEntity],
        apples: tuple[Apple, ...],
        next_tick: int,
        capture_fraction: float | None,
    ) -> tuple[
        tuple[Apple, ...],
        tuple[ContactEvent, ...],
    ]:
        """
        Resolve contested apples without entity-order bias.

        The first entity to contact an apple consumes it.
        Simultaneous contact is resolved using seeded randomness.
        """

        pending: list[
            tuple[
                float,
                Apple,
                list[tuple[float, str]],
            ]
        ] = []

        sweeps = []
        for previous in previous_entities:
            current = updated_entities[previous.entity_id]
            left = min(previous.x, current.x) - previous.radius
            right = max(previous.x, current.x) + previous.radius
            sweeps.append((previous, current, left, right))

        for apple in apples:
            if apple.consumed:
                continue

            candidates: list[tuple[float, str]] = []

            apple_left, apple_right = apple.x - apple.radius, apple.x + apple.radius
            for previous, current, left, right in sweeps:
                if apple_left > right or apple_right < left:
                    continue

                fraction = apple_contact_time(
                    previous,
                    current,
                    apple,
                )

                if fraction is None:
                    continue

                if not self._before_capture(
                    fraction,
                    capture_fraction,
                ):
                    continue

                candidates.append(
                    (
                        fraction,
                        previous.entity_id,
                    )
                )

            if not candidates:
                continue

            candidates.sort()

            pending.append(
                (
                    candidates[0][0],
                    apple,
                    candidates,
                )
            )

        pending.sort(
            key=lambda item: (
                item[0],
                item[1].entity_id,
            )
        )

        consumed_ids: set[str] = set()
        events: list[ContactEvent] = []

        for first_fraction, apple, candidates in pending:
            tied = [
                candidate
                for candidate in candidates
                if math.isclose(
                    candidate[0],
                    first_fraction,
                    rel_tol=0.0,
                    abs_tol=CONTACT_TIME_TOLERANCE,
                )
            ]

            if len(tied) == 1:
                fraction, entity_id = tied[0]
            else:
                # Stable ordering ensures that changing entity
                # iteration order cannot change the result.
                tied.sort(
                    key=lambda item: item[1]
                )

                fraction, entity_id = self._rng.choice(tied)

            entity = updated_entities[entity_id]

            updated, consumed = consume_apple(
                entity,
                apple,
                effective_tick=next_tick,
                config=self.config,
            )

            if not consumed.consumed:
                continue

            updated_entities[entity_id] = updated
            consumed_ids.add(apple.entity_id)

            events.append(
                ContactEvent(
                    entity_id=entity_id,
                    object_id=apple.entity_id,
                    fraction=fraction,
                )
            )

        remaining_apples = tuple(
            apple
            for apple in apples
            if (
                not apple.consumed
                and apple.entity_id not in consumed_ids
            )
        )

        return remaining_apples, tuple(events)

    # ========================================================
    # Modifier expiration events
    # ========================================================

    @staticmethod
    def _collect_expired_modifiers(
        previous_entities: tuple[MovingEntity, ...],
        current_tick: int,
        next_tick: int,
    ) -> tuple[ModifierExpired, ...]:
        """Report modifiers expiring at this tick boundary."""

        events: list[ModifierExpired] = []

        for entity in previous_entities:
            if (
                entity.boost is not None
                and entity.boost.is_active(current_tick)
                and not entity.boost.is_active(next_tick)
            ):
                events.append(
                    ModifierExpired(
                        entity_id=entity.entity_id,
                        modifier="boost",
                    )
                )

            if isinstance(entity, Runner):
                if (
                    entity.penalty is not None
                    and entity.penalty.is_active(current_tick)
                    and not entity.penalty.is_active(next_tick)
                ):
                    events.append(
                        ModifierExpired(
                            entity_id=entity.entity_id,
                            modifier="penalty",
                        )
                    )

        return tuple(
            sorted(
                events,
                key=lambda event: (
                    event.entity_id,
                    event.modifier,
                ),
            )
        )

    # ========================================================
    # Simulation step
    # ========================================================

    def step(
        self,
        actions: Mapping[str, Action | int],
    ) -> tuple[GameState, StepEvents]:
        """
        Advance the simulation by exactly one fixed timestep.

        All actions are evaluated against the same initial
        simulation state.

        Speed changes caused by contacts become effective
        at the next simulation tick.
        """

        previous_state = self.get_state()

        if previous_state.is_finished:
            raise RuntimeError(
                "Cannot step a terminated match. "
                "Call reset() first."
            )

        validated_actions = self._validate_actions(
            actions,
        )

        current_tick = previous_state.tick
        next_tick = current_tick + 1

        previous_entities: tuple[MovingEntity, ...] = (
            previous_state.runners
        )

        if previous_state.ghost is not None:
            previous_entities = (
                *previous_entities,
                previous_state.ghost,
            )

        # ----------------------------------------------------
        # 1. Advance all entities simultaneously.
        # ----------------------------------------------------

        pursuit = self.pursuit
        updated_entities: dict[str, MovingEntity] = {
            entity.entity_id: advance_entity(
                entity,
                validated_actions[entity.entity_id],
                current_tick,
                self.config,
                pursuit if isinstance(entity, Ghost) else None,
            )
            for entity in previous_entities
        }

        projected_runners = tuple(
            updated_entities[runner.entity_id]
            for runner in previous_state.runners
        )

        projected_ghost = None

        if previous_state.ghost is not None:
            projected_ghost = updated_entities[
                previous_state.ghost.entity_id
            ]

        # ----------------------------------------------------
        # 2. Ensure the projected movement region exists.
        # ----------------------------------------------------

        obstacles, apples = self._extend_world(
            previous_state.obstacles,
            previous_state.apples,
            tuple(updated_entities.values()),
        )

        # ----------------------------------------------------
        # 3. Find the earliest capture.
        # ----------------------------------------------------

        captures = self._find_captures(
            previous_state.ghost,
            projected_ghost,
            previous_state.runners,
            projected_runners,
        )

        capture_fraction = (
            captures[0].fraction
            if captures
            else None
        )

        # ----------------------------------------------------
        # 4. Resolve contacts occurring before capture.
        # ----------------------------------------------------

        obstacle_events = self._resolve_obstacle_collisions(
            previous_state.runners,
            updated_entities,
            obstacles,
            next_tick,
            capture_fraction,
        )

        apples, apple_events = self._resolve_apple_collection(
            previous_entities,
            updated_entities,
            apples,
            next_tick,
            capture_fraction,
        )

        expired_modifiers = self._collect_expired_modifiers(
            previous_entities,
            current_tick,
            next_tick,
        )

        # ----------------------------------------------------
        # 5. Stop movement at the first capture position.
        # ----------------------------------------------------

        if capture_fraction is not None:
            for previous in previous_entities:
                current = updated_entities[
                    previous.entity_id
                ]

                position = interpolate_position(
                    previous.position,
                    current.position,
                    capture_fraction,
                )

                updated_entities[previous.entity_id] = replace(
                    current,
                    position=position,
                )

        captured_ids = frozenset(
            event.object_id
            for event in captures
        )

        for runner_id in captured_ids:
            runner = updated_entities[runner_id]

            updated_entities[runner_id] = replace(
                runner,
                alive=False,
                velocity=Vector2(),
            )

        # ----------------------------------------------------
        # 6. Reconstruct the typed entity collections.
        # ----------------------------------------------------

        runners = tuple(
            updated_entities[runner.entity_id] for runner in previous_state.runners
        )

        ghost = None

        if previous_state.ghost is not None:
            ghost = updated_entities[previous_state.ghost.entity_id]

        # ----------------------------------------------------
        # 7. Determine termination.
        # ----------------------------------------------------

        result: GameResult | None = None

        if captures:
            result = GameResult(
                reason=TerminationReason.CAPTURE,
                tick=next_tick,
                simulation_hz=previous_state.simulation_hz,
                runner_ids=previous_state.runner_ids,
                captured_runner_ids=tuple(
                    sorted(captured_ids)
                ),
            )

        elif next_tick >= self.config.game.match_duration_ticks:
            result = GameResult(
                reason=TerminationReason.TIMEOUT,
                tick=next_tick,
                simulation_hz=previous_state.simulation_hz,
                runner_ids=previous_state.runner_ids,
            )

        # ----------------------------------------------------
        # 8. Remove obsolete world objects.
        # ----------------------------------------------------

        runners, obstacles, apples = self._cleanup_world(
            runners,
            ghost,
            obstacles,
            apples,
        )

        # ----------------------------------------------------
        # 9. Publish the immutable simulation snapshot.
        # ----------------------------------------------------

        new_state = GameState(
            runners=runners,
            ghost=ghost,
            obstacles=obstacles,
            apples=apples,
            simulation_hz=previous_state.simulation_hz,
            tick=next_tick,
            result=result,
        )

        overtakes, passes = [], []
        if ghost:
            for old, new in zip(previous_state.runners, runners, strict=True):
                before = old.x - previous_state.ghost.x
                after = new.x - ghost.x
                if (before >= 0 > after) or (before < 0 <= after):
                    fraction = before / (before - after)
                    if capture_fraction is not None:
                        fraction *= capture_fraction
                    event = ContactEvent(ghost.entity_id, old.entity_id, fraction)
                    (overtakes if after < 0 else passes).append(event)

        events = StepEvents(
            tick=next_tick,
            collected_apples=apple_events,
            obstacle_collisions=obstacle_events,
            captures=captures,
            expired_modifiers=expired_modifiers,
            ghost_vx=ghost.velocity.x if ghost else 0.0,
            overtakes=tuple(overtakes),
            runners_passing_ghost=tuple(passes),
        )

        self._state = new_state

        return new_state, events

    # ========================================================
    # Observations
    # ========================================================

    def get_observation(
        self,
        entity_id: str,
    ) -> EntityObservation:
        """
        Return an immutable observation for an entity.

        The observation contains no human-versus-AI
        controller identity.
        """

        state = self.get_state()

        is_ghost = (
            state.ghost is not None
            and state.ghost.entity_id == entity_id
        )

        if is_ghost:
            entity = state.ghost
            other_runners = state.active_runners
            ghost = None

        else:
            entity = state.get_runner(entity_id)

            other_runners = tuple(
                runner
                for runner in state.active_runners
                if runner.entity_id != entity_id
            )

            ghost = state.ghost

        return EntityObservation(
            entity=entity,
            other_runners=other_runners,
            ghost=ghost,
            obstacles=state.obstacles,
            apples=state.active_apples,
            tick=state.tick,
            simulation_hz=state.simulation_hz,
            world_height=self.config.world.height,
            remaining_seconds=state.remaining_seconds(
                self.config.game.match_duration_ticks,
            ),
        )

    # ========================================================
    # Manual termination
    # ========================================================

    def abort(self) -> GameState:
        """Abort the current match without awarding a winner."""

        state = self.get_state()

        if state.is_finished:
            return state

        result = GameResult(
            reason=TerminationReason.ABORTED,
            tick=state.tick,
            simulation_hz=state.simulation_hz,
            runner_ids=state.runner_ids,
        )

        self._state = replace(
            state,
            result=result,
        )

        return self._state
