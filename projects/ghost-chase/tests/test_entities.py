
"""Tests for Ghost Chase simulation entities."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.config import DEFAULT_CONFIG
from src.environment import (
    Action,
    Apple,
    EntityType,
    GameResult,
    GameState,
    Ghost,
    Obstacle,
    Runner,
    RunnerOutcome,
    SpeedModifier,
    TerminationReason,
    Vector2,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def runner() -> Runner:
    physics = DEFAULT_CONFIG.physics

    return Runner(
        entity_id="runner_0",
        position=Vector2(400.0, 300.0),
        velocity=Vector2(physics.runner_base_speed, 0.0),
        radius=physics.runner_radius,
        base_speed=physics.runner_base_speed,
        vertical_speed=physics.runner_vertical_speed,
    )


@pytest.fixture
def second_runner(runner: Runner) -> Runner:
    return replace(
        runner,
        entity_id="runner_1",
        position=Vector2(400.0, 400.0),
    )


@pytest.fixture
def ghost() -> Ghost:
    physics = DEFAULT_CONFIG.physics

    return Ghost(
        entity_id="ghost_0",
        position=Vector2(100.0, 360.0),
        velocity=Vector2(physics.ghost_base_speed, 0.0),
        radius=physics.ghost_radius,
        base_speed=physics.ghost_base_speed,
        vertical_speed=physics.ghost_vertical_speed,
        capture_radius=physics.ghost_capture_radius,
    )


@pytest.fixture
def obstacle() -> Obstacle:
    return Obstacle(
        entity_id="obstacle_0",
        position=Vector2(800.0, 100.0),
        width=40.0,
        height=150.0,
    )


@pytest.fixture
def apple() -> Apple:
    return Apple(
        entity_id="apple_0",
        position=Vector2(850.0, 350.0),
        radius=DEFAULT_CONFIG.physics.apple_radius,
    )


@pytest.fixture
def state(
    runner: Runner,
    second_runner: Runner,
    ghost: Ghost,
    obstacle: Obstacle,
    apple: Apple,
) -> GameState:
    return GameState(
        runners=(runner, second_runner),
        ghost=ghost,
        obstacles=(obstacle,),
        apples=(apple,),
        simulation_hz=DEFAULT_CONFIG.game.simulation_hz,
    )


# ============================================================
# Actions
# ============================================================


class TestAction:

    def test_discrete_action_values(self) -> None:
        assert Action.MOVE_UP.value == 0
        assert Action.STAY.value == 1
        assert Action.MOVE_DOWN.value == 2

    def test_action_space_size(self) -> None:
        assert len(Action) == 3

    def test_action_from_integer(self) -> None:
        assert Action(0) is Action.MOVE_UP
        assert Action(1) is Action.STAY
        assert Action(2) is Action.MOVE_DOWN

    def test_invalid_action(self) -> None:
        with pytest.raises(ValueError):
            Action(3)


# ============================================================
# Vector2
# ============================================================


class TestVector2:

    def test_default_values(self) -> None:
        vector = Vector2()

        assert vector.x == 0.0
        assert vector.y == 0.0

    def test_magnitude(self) -> None:
        assert Vector2(3.0, 4.0).magnitude == 5.0

    def test_distance(self) -> None:
        first = Vector2(0.0, 0.0)
        second = Vector2(3.0, 4.0)

        assert first.distance_to(second) == 5.0

    def test_addition(self) -> None:
        assert (
            Vector2(1.0, 2.0) + Vector2(3.0, 4.0)
            == Vector2(4.0, 6.0)
        )

    def test_subtraction(self) -> None:
        assert (
            Vector2(5.0, 8.0) - Vector2(2.0, 3.0)
            == Vector2(3.0, 5.0)
        )

    def test_multiplication(self) -> None:
        assert (
            Vector2(2.0, 3.0) * 2.0
            == Vector2(4.0, 6.0)
        )

        assert (
            2.0 * Vector2(2.0, 3.0)
            == Vector2(4.0, 6.0)
        )

    def test_immutable_vector(self) -> None:
        vector = Vector2(1.0, 2.0)

        with pytest.raises(FrozenInstanceError):
            vector.x = 10.0

    @pytest.mark.parametrize(
        "value",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
    )
    def test_invalid_coordinates(self, value: float) -> None:
        with pytest.raises(ValueError):
            Vector2(value, 0.0)


# ============================================================
# Speed modifiers
# ============================================================


class TestSpeedModifier:

    def test_active_modifier(self) -> None:
        modifier = SpeedModifier(1.35, 270)

        assert modifier.is_active(120)
        assert modifier.is_active(269)

    def test_expiration_boundary(self) -> None:
        modifier = SpeedModifier(1.35, 270)

        assert not modifier.is_active(270)
        assert not modifier.is_active(271)

    def test_remaining_ticks(self) -> None:
        modifier = SpeedModifier(1.35, 270)

        assert modifier.remaining_ticks(120) == 150
        assert modifier.remaining_ticks(270) == 0
        assert modifier.remaining_ticks(300) == 0

    def test_remaining_seconds(self) -> None:
        modifier = SpeedModifier(1.35, 270)

        assert modifier.remaining_seconds(
            current_tick=120,
            simulation_hz=60,
        ) == 2.5

    def test_penalty_modifier(self) -> None:
        modifier = SpeedModifier(0.60, 90)

        assert modifier.multiplier == 0.60
        assert modifier.is_active(50)

    @pytest.mark.parametrize(
        ("multiplier", "expires_at_tick"),
        [
            (0.0, 100),
            (-1.0, 100),
            (float("nan"), 100),
            (float("inf"), 100),
            (1.35, -1),
            (1.35, 100.5),
        ],
    )
    def test_invalid_modifier(
        self,
        multiplier,
        expires_at_tick,
    ) -> None:
        with pytest.raises(ValueError):
            SpeedModifier(
                multiplier,
                expires_at_tick,
            )


# ============================================================
# Runner
# ============================================================


class TestRunner:

    def test_entity_type(self, runner: Runner) -> None:
        assert runner.entity_type is EntityType.RUNNER

    def test_initial_state(self, runner: Runner) -> None:
        assert runner.alive
        assert runner.boost is None
        assert runner.penalty is None
        assert runner.next_penalty_tick == 0
        assert runner.penalized_obstacle_ids == frozenset()

    def test_bounds(self, runner: Runner) -> None:
        assert runner.left == runner.x - runner.radius
        assert runner.right == runner.x + runner.radius
        assert runner.top == runner.y - runner.radius
        assert runner.bottom == runner.y + runner.radius
        assert runner.diameter == runner.radius * 2

    def test_immutable_runner(self, runner: Runner) -> None:
        with pytest.raises(FrozenInstanceError):
            runner.position = Vector2(0.0, 0.0)

    def test_update_runner(self, runner: Runner) -> None:
        updated = replace(
            runner,
            position=Vector2(500.0, 200.0),
        )

        assert updated.x == 500.0
        assert updated.y == 200.0

        assert runner.x == 400.0
        assert runner.y == 300.0

    def test_active_boost(self, runner: Runner) -> None:
        boosted = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
        )

        assert boosted.has_active_boost(100)
        assert not boosted.has_active_boost(150)
        assert not runner.has_active_boost(100)

    def test_active_penalty(self, runner: Runner) -> None:
        slowed = replace(
            runner,
            penalty=SpeedModifier(0.60, 90),
        )

        assert slowed.has_active_penalty(50)
        assert not slowed.has_active_penalty(90)
        assert not runner.has_active_penalty(50)

    def test_boost_and_penalty_can_coexist(
        self,
        runner: Runner,
    ) -> None:
        updated = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
            penalty=SpeedModifier(0.60, 90),
        )

        assert updated.has_active_boost(50)
        assert updated.has_active_penalty(50)

    def test_obstacle_tracking(
        self,
        runner: Runner,
    ) -> None:
        updated = replace(
            runner,
            penalized_obstacle_ids=(
                runner.penalized_obstacle_ids
                | {"obstacle_0"}
            ),
        )

        assert "obstacle_0" in updated.penalized_obstacle_ids
        assert "obstacle_0" not in runner.penalized_obstacle_ids

    def test_no_controller_identity(self, runner: Runner) -> None:
        fields = runner.__dataclass_fields__

        assert "controller" not in fields
        assert "is_human" not in fields
        assert "is_ai" not in fields

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"radius": 0},
            {"base_speed": -1},
            {"vertical_speed": 0},
            {"entity_id": ""},
            {"next_penalty_tick": -1},
            {"boost": SpeedModifier(0.60, 100)},
            {"penalty": SpeedModifier(1.35, 100)},
        ],
    )
    def test_invalid_runner(
        self,
        runner: Runner,
        kwargs,
    ) -> None:
        with pytest.raises(ValueError):
            replace(runner, **kwargs)


# ============================================================
# Ghost
# ============================================================


class TestGhost:

    def test_entity_type(self, ghost: Ghost) -> None:
        assert ghost.entity_type is EntityType.GHOST

    def test_ghost_has_no_penalty(self, ghost: Ghost) -> None:
        assert not hasattr(ghost, "penalty")
        assert not hasattr(ghost, "penalized_obstacle_ids")

    def test_ghost_supports_boost(self, ghost: Ghost) -> None:
        boosted = replace(
            ghost,
            boost=SpeedModifier(1.35, 150),
        )

        assert boosted.has_active_boost(100)
        assert not boosted.has_active_boost(150)

    def test_invalid_capture_radius(
        self,
        ghost: Ghost,
    ) -> None:
        with pytest.raises(ValueError):
            replace(ghost, capture_radius=0.0)


# ============================================================
# Obstacle
# ============================================================


class TestObstacle:

    def test_entity_type(self, obstacle: Obstacle) -> None:
        assert obstacle.entity_type is EntityType.OBSTACLE

    def test_bounds(self, obstacle: Obstacle) -> None:
        assert obstacle.left == 800.0
        assert obstacle.right == 840.0
        assert obstacle.top == 100.0
        assert obstacle.bottom == 250.0

    def test_center(self, obstacle: Obstacle) -> None:
        assert obstacle.center == Vector2(820.0, 175.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"width": 0},
            {"height": -1},
            {"entity_id": ""},
        ],
    )
    def test_invalid_obstacle(
        self,
        obstacle: Obstacle,
        kwargs,
    ) -> None:
        with pytest.raises(ValueError):
            replace(obstacle, **kwargs)


# ============================================================
# Apple
# ============================================================


class TestApple:

    def test_entity_type(self, apple: Apple) -> None:
        assert apple.entity_type is EntityType.APPLE

    def test_initial_state(self, apple: Apple) -> None:
        assert not apple.consumed

    def test_consumed_apple(self, apple: Apple) -> None:
        consumed = replace(
            apple,
            consumed=True,
        )

        assert consumed.consumed
        assert not apple.consumed

    def test_invalid_radius(self, apple: Apple) -> None:
        with pytest.raises(ValueError):
            replace(apple, radius=0.0)


# ============================================================
# Game result
# ============================================================


class TestGameResult:

    def test_single_runner_capture(self) -> None:
        result = GameResult(
            reason=TerminationReason.CAPTURE,
            tick=100,
            simulation_hz=60,
            runner_ids=("runner_0",),
            captured_runner_ids=("runner_0",),
        )

        assert result.ghost_succeeded is True

        assert (
            result.outcome_for_runner("runner_0")
            is RunnerOutcome.LOSS
        )

        assert not result.is_draw
        assert result.winning_runner_ids == ()

    def test_competitive_capture(self) -> None:
        result = GameResult(
            reason=TerminationReason.CAPTURE,
            tick=1800,
            simulation_hz=60,
            runner_ids=("runner_0", "runner_1"),
            captured_runner_ids=("runner_1",),
        )

        assert result.ghost_succeeded is True
        assert result.elapsed_seconds == 30.0

        assert (
            result.outcome_for_runner("runner_0")
            is RunnerOutcome.WIN
        )
        assert (
            result.outcome_for_runner("runner_1")
            is RunnerOutcome.LOSS
        )

        assert result.winning_runner_ids == ("runner_0",)

    def test_simultaneous_capture(self) -> None:
        result = GameResult(
            reason=TerminationReason.CAPTURE,
            tick=100,
            simulation_hz=60,
            runner_ids=("runner_0", "runner_1"),
            captured_runner_ids=("runner_0", "runner_1"),
        )

        assert result.is_draw
        assert result.ghost_succeeded is True
        assert result.winning_runner_ids == ()

        for runner_id in result.runner_ids:
            assert (
                result.outcome_for_runner(runner_id)
                is RunnerOutcome.DRAW
            )

    def test_timeout(self) -> None:
        result = GameResult(
            reason=TerminationReason.TIMEOUT,
            tick=3600,
            simulation_hz=60,
            runner_ids=("runner_0", "runner_1"),
        )

        assert result.ghost_succeeded is False
        assert result.elapsed_seconds == 60.0

        assert result.winning_runner_ids == (
            "runner_0",
            "runner_1",
        )

    def test_aborted_match(self) -> None:
        result = GameResult(
            reason=TerminationReason.ABORTED,
            tick=500,
            simulation_hz=60,
            runner_ids=("runner_0", "runner_1"),
        )

        assert result.ghost_succeeded is None
        assert result.winning_runner_ids == ()

        assert (
            result.outcome_for_runner("runner_0")
            is RunnerOutcome.ABORTED
        )

    def test_unknown_runner(self) -> None:
        result = GameResult(
            reason=TerminationReason.TIMEOUT,
            tick=3600,
            simulation_hz=60,
            runner_ids=("runner_0",),
        )

        with pytest.raises(KeyError):
            result.outcome_for_runner("unknown")

    def test_capture_requires_captured_runner(self) -> None:
        with pytest.raises(ValueError):
            GameResult(
                reason=TerminationReason.CAPTURE,
                tick=100,
                simulation_hz=60,
                runner_ids=("runner_0",),
            )

    def test_captured_runner_must_exist(self) -> None:
        with pytest.raises(ValueError):
            GameResult(
                reason=TerminationReason.CAPTURE,
                tick=100,
                simulation_hz=60,
                runner_ids=("runner_0",),
                captured_runner_ids=("unknown",),
            )

    def test_timeout_cannot_contain_capture(self) -> None:
        with pytest.raises(ValueError):
            GameResult(
                reason=TerminationReason.TIMEOUT,
                tick=3600,
                simulation_hz=60,
                runner_ids=("runner_0",),
                captured_runner_ids=("runner_0",),
            )


# ============================================================
# Game state
# ============================================================


class TestGameState:

    def test_initial_state(self, state: GameState) -> None:
        assert state.tick == 0
        assert state.elapsed_seconds == 0.0
        assert not state.is_finished
        assert state.result is None

        assert len(state.runners) == 2
        assert len(state.active_runners) == 2
        assert len(state.active_apples) == 1

    def test_runner_only_environment(
        self,
        runner: Runner,
    ) -> None:
        state = GameState(
            runners=(runner,),
            simulation_hz=60,
        )

        assert state.ghost is None
        assert len(state.runners) == 1

    def test_single_runner_with_ghost(
        self,
        runner: Runner,
        ghost: Ghost,
    ) -> None:
        state = GameState(
            runners=(runner,),
            ghost=ghost,
            simulation_hz=60,
        )

        assert state.ghost is ghost

    def test_get_runner(self, state: GameState) -> None:
        runner = state.get_runner("runner_0")

        assert runner.entity_id == "runner_0"

    def test_unknown_runner(self, state: GameState) -> None:
        with pytest.raises(KeyError):
            state.get_runner("unknown")

    def test_elapsed_time(self, state: GameState) -> None:
        updated = replace(state, tick=120)

        assert updated.elapsed_seconds == 2.0

    def test_remaining_time(self, state: GameState) -> None:
        updated = replace(state, tick=120)

        assert updated.remaining_seconds(3600) == 58.0

    def test_remaining_time_never_negative(
        self,
        state: GameState,
    ) -> None:
        updated = replace(state, tick=4000)

        assert updated.remaining_seconds(3600) == 0.0

    def test_consumed_apples_excluded(
        self,
        state: GameState,
    ) -> None:
        consumed = replace(
            state.apples[0],
            consumed=True,
        )

        updated = replace(
            state,
            apples=(consumed,),
        )

        assert updated.active_apples == ()

    def test_duplicate_entity_ids(
        self,
        runner: Runner,
    ) -> None:
        with pytest.raises(ValueError):
            GameState(
                runners=(runner, runner),
                simulation_hz=60,
            )

    def test_empty_runner_collection(self) -> None:
        with pytest.raises(ValueError):
            GameState(
                runners=(),
                simulation_hz=60,
            )

    def test_dead_runner_requires_result(
        self,
        state: GameState,
    ) -> None:
        captured = replace(
            state.runners[1],
            alive=False,
        )

        with pytest.raises(ValueError):
            replace(
                state,
                runners=(state.runners[0], captured),
            )

    def test_finished_state(self, state: GameState) -> None:
        captured = replace(
            state.runners[1],
            alive=False,
        )

        result = GameResult(
            reason=TerminationReason.CAPTURE,
            tick=1800,
            simulation_hz=60,
            runner_ids=state.runner_ids,
            captured_runner_ids=(captured.entity_id,),
        )

        finished = replace(
            state,
            runners=(state.runners[0], captured),
            tick=1800,
            result=result,
        )

        assert finished.is_finished
        assert len(finished.active_runners) == 1

        assert (
            finished.result.outcome_for_runner("runner_0")
            is RunnerOutcome.WIN
        )

    def test_result_tick_mismatch(
        self,
        state: GameState,
    ) -> None:
        result = GameResult(
            reason=TerminationReason.TIMEOUT,
            tick=3600,
            simulation_hz=60,
            runner_ids=state.runner_ids,
        )

        with pytest.raises(ValueError):
            replace(
                state,
                tick=100,
                result=result,
            )

    def test_capture_state_mismatch(
        self,
        state: GameState,
    ) -> None:
        result = GameResult(
            reason=TerminationReason.CAPTURE,
            tick=100,
            simulation_hz=60,
            runner_ids=state.runner_ids,
            captured_runner_ids=("runner_1",),
        )

        with pytest.raises(ValueError):
            replace(
                state,
                tick=100,
                result=result,
            )

    def test_immutable_state(self, state: GameState) -> None:
        with pytest.raises(FrozenInstanceError):
            state.tick = 100
