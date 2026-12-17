"""Integration tests for the Ghost Chase simulation."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.config import DEFAULT_CONFIG

from src.environment import (
    Action,
    Apple,
    GhostChaseEnvironment,
    Obstacle,
    RunnerOutcome,
    SpeedModifier,
    TerminationReason,
    Vector2,
    get_effective_speed,
)


CONFIG = DEFAULT_CONFIG


# ============================================================
# Helpers and fixtures
# ============================================================


def stay_actions(
    env: GhostChaseEnvironment,
) -> dict[str, Action]:
    """Generate neutral actions for every active entity."""

    return {
        entity_id: Action.STAY
        for entity_id in env.active_entity_ids
    }


def short_config():
    """A configuration with one-second matches."""

    return replace(
        CONFIG,
        game=replace(
            CONFIG.game,
            match_duration_seconds=1,
        ),
    )


@pytest.fixture
def env() -> GhostChaseEnvironment:
    environment = GhostChaseEnvironment(CONFIG)

    environment.reset(seed=42)

    return environment


@pytest.fixture
def solo() -> GhostChaseEnvironment:
    environment = GhostChaseEnvironment(
        CONFIG,
        runner_count=1,
        include_ghost=False,
    )

    environment.reset(seed=42)

    return environment


def setup_capture(
    env: GhostChaseEnvironment,
    *,
    first_x: float = 134.25,
    second_x: float = 134.75,
    tick: int = 0,
    apples: tuple[Apple, ...] = (),
    obstacles: tuple[Obstacle, ...] = (),
) -> None:
    """
    Create a controlled scenario where a boosted ghost
    is about to capture one or both runners.
    """

    state = env.state

    ghost = replace(
        state.ghost,
        position=Vector2(100.0, 360.0),
        # Already cruising under boost as this contact-order fixture begins.
        velocity=Vector2(state.ghost.base_speed * 1.35, 0.0),
        boost=SpeedModifier(
            1.35,
            tick + 100,
        ),
    )

    first = replace(
        state.runners[0],
        position=Vector2(first_x, 360.0),
    )

    second = replace(
        state.runners[1],
        position=Vector2(second_x, 360.0),
    )

    env._state = replace(
        state,
        tick=tick,
        ghost=ghost,
        runners=(first, second),
        obstacles=obstacles,
        apples=apples,
    )


# ============================================================
# Initialization
# ============================================================


class TestInitialization:

    def test_environment_requires_reset(self) -> None:
        env = GhostChaseEnvironment()

        with pytest.raises(RuntimeError):
            env.get_state()

    def test_step_before_reset(self) -> None:
        env = GhostChaseEnvironment()

        with pytest.raises(RuntimeError):
            env.step({})

    @pytest.mark.parametrize(
        "runner_count",
        [0, 3, -1, True],
    )
    def test_invalid_runner_count(
        self,
        runner_count,
    ) -> None:
        with pytest.raises(ValueError):
            GhostChaseEnvironment(
                runner_count=runner_count,
            )

    def test_default_configuration(self, env) -> None:
        state = env.state

        assert len(state.runners) == 2
        assert state.ghost is not None

        assert state.tick == 0
        assert state.result is None
        assert not env.is_terminated()

    def test_runner_only_configuration(self, solo) -> None:
        assert len(solo.state.runners) == 1
        assert solo.state.ghost is None

    def test_solo_survival_configuration(self) -> None:
        env = GhostChaseEnvironment(
            runner_count=1,
            include_ghost=True,
        )

        state = env.reset(seed=42)

        assert len(state.runners) == 1
        assert state.ghost is not None

    def test_two_runners_without_ghost(self) -> None:
        env = GhostChaseEnvironment(
            runner_count=2,
            include_ghost=False,
        )

        state = env.reset(seed=42)

        assert len(state.runners) == 2
        assert state.ghost is None

    def test_identical_runner_physics(self, env) -> None:
        first, second = env.state.runners

        assert first.base_speed == second.base_speed
        assert first.vertical_speed == second.vertical_speed
        assert first.radius == second.radius

        assert first.x == second.x

    def test_symmetric_spawn_positions(self, env) -> None:
        first, second = env.state.runners
        ghost = env.state.ghost

        assert first.position.distance_to(
            ghost.position,
        ) == pytest.approx(
            second.position.distance_to(
                ghost.position,
            )
        )

    def test_initial_world_generated(self, env) -> None:
        assert env.state.obstacles

        assert all(
            obstacle.x >= CONFIG.world.safe_spawn_distance
            for obstacle in env.state.obstacles
        )

    def test_active_entity_ids(self, env) -> None:
        assert env.active_entity_ids == (
            "runner_0",
            "runner_1",
            "ghost_0",
        )

    def test_immutable_state(self, env) -> None:
        with pytest.raises(FrozenInstanceError):
            env.state.tick = 100

    def test_reset_after_step(self, env) -> None:
        env.step(stay_actions(env))

        state = env.reset(seed=42)

        assert state.tick == 0
        assert not state.is_finished


# ============================================================
# Actions and movement
# ============================================================


class TestSimulationStep:

    def test_step_advances_one_tick(self, env) -> None:
        state, events = env.step(stay_actions(env))

        assert state.tick == 1
        assert events.tick == 1

    def test_step_elapsed_seconds(self, env) -> None:
        for _ in range(60):
            env.step(stay_actions(env))

        assert env.state.elapsed_seconds == 1.0

    def test_horizontal_movement(self, env) -> None:
        previous = env.state

        state, _ = env.step(stay_actions(env))

        for old, new in zip(
            previous.runners,
            state.runners,
        ):
            expected = (
                old.x
                + old.base_speed * CONFIG.game.delta_time
            )

            assert new.x == pytest.approx(expected)

    def test_simultaneous_vertical_actions(self, env) -> None:
        previous = env.state

        state, _ = env.step({
            "runner_0": Action.MOVE_UP,
            "runner_1": Action.MOVE_DOWN,
            "ghost_0": Action.STAY,
        })

        assert state.runners[0].y < previous.runners[0].y

        assert state.runners[1].y > previous.runners[1].y

        assert state.ghost.y == previous.ghost.y

    def test_integer_actions_accepted(self, env) -> None:
        state, _ = env.step({
            "runner_0": 0,
            "runner_1": 2,
            "ghost_0": 1,
        })

        assert state.tick == 1

    def test_missing_action(self, env) -> None:
        with pytest.raises(ValueError):
            env.step({
                "runner_0": Action.STAY,
            })

        assert env.state.tick == 0

    def test_unknown_entity_action(self, env) -> None:
        actions = stay_actions(env)
        actions["unknown"] = Action.STAY

        with pytest.raises(ValueError):
            env.step(actions)

        assert env.state.tick == 0

    @pytest.mark.parametrize(
        "action",
        [-1, 3, 1.0, "up", None, True],
    )
    def test_invalid_action(self, env, action) -> None:
        actions = stay_actions(env)

        actions["runner_0"] = action

        previous = env.state

        with pytest.raises(ValueError):
            env.step(actions)

        assert env.state is previous

    def test_invalid_action_container(self, env) -> None:
        with pytest.raises(TypeError):
            env.step([0, 1, 2])

    def test_previous_snapshot_unchanged(self, env) -> None:
        previous = env.state

        env.step(stay_actions(env))

        assert previous.tick == 0
        assert env.state.tick == 1

    def test_action_mapping_order_independence(self) -> None:
        first = GhostChaseEnvironment()
        second = GhostChaseEnvironment()

        first.reset(seed=42)
        second.reset(seed=42)

        actions = {
            "runner_0": Action.MOVE_UP,
            "runner_1": Action.MOVE_DOWN,
            "ghost_0": Action.STAY,
        }

        reversed_actions = dict(
            reversed(list(actions.items()))
        )

        assert first.step(actions) == (
            second.step(reversed_actions)
        )

    def test_runner_runner_overlap_allowed(self, env) -> None:
        state = env.state

        second = replace(
            state.runners[1],
            position=state.runners[0].position,
        )

        env._state = replace(
            state,
            runners=(
                state.runners[0],
                second,
            ),
        )

        state, _ = env.step(stay_actions(env))

        assert state.runners[0].position == (
            state.runners[1].position
        )

        assert not state.is_finished


# ============================================================
# Obstacle penalties
# ============================================================


class TestObstacleResolution:

    def test_obstacle_penalty_applied(self, solo) -> None:
        state = solo.state

        runner = replace(
            state.runners[0],
            position=Vector2(100.0, 120.0),
        )

        obstacle = Obstacle(
            entity_id="test_obstacle",
            position=Vector2(117.0, 100.0),
            width=20.0,
            height=40.0,
        )

        solo._state = replace(
            state,
            runners=(runner,),
            obstacles=(obstacle,),
            apples=(),
        )

        state, events = solo.step(
            stay_actions(solo),
        )

        assert len(events.obstacle_collisions) == 1

        assert (
            events.obstacle_collisions[0].object_id
            == obstacle.entity_id
        )

        updated = state.runners[0]

        assert updated.penalty is not None

        assert updated.penalty.expires_at_tick == 91

        # The contact occurred during tick 0, so movement
        # during that tick still used the normal speed.
        assert updated.x - runner.x == pytest.approx(
            runner.base_speed * CONFIG.game.delta_time
        )

        # The following tick uses the obstacle penalty.
        next_state, next_events = solo.step(
            stay_actions(solo),
        )

        assert next_state.runners[0].x - updated.x == (
            pytest.approx(
                150.0 * CONFIG.game.delta_time
            )
        )

        assert not next_events.obstacle_collisions

    def test_ghost_ignores_obstacles(self, env) -> None:
        state = env.state

        obstacle = Obstacle(
            entity_id="test_obstacle",
            position=Vector2(
                state.ghost.x,
                state.ghost.y - 30.0,
            ),
            width=40.0,
            height=60.0,
        )

        env._state = replace(
            state,
            obstacles=(obstacle,),
            apples=(),
        )

        updated, events = env.step(
            stay_actions(env),
        )

        assert not events.obstacle_collisions

        assert updated.ghost.x - state.ghost.x == (
            pytest.approx(
                state.ghost.base_speed
                * CONFIG.game.delta_time
            )
        )

    def test_both_runners_can_hit_same_obstacle(
        self,
        env,
    ) -> None:
        state = env.state

        first = replace(
            state.runners[0],
            position=Vector2(200.0, 200.0),
        )

        second = replace(
            state.runners[1],
            position=Vector2(200.0, 250.0),
        )

        obstacle = Obstacle(
            entity_id="test_obstacle",
            position=Vector2(217.0, 150.0),
            width=30.0,
            height=150.0,
        )

        env._state = replace(
            state,
            runners=(first, second),
            obstacles=(obstacle,),
            apples=(),
        )

        state, events = env.step(stay_actions(env))

        assert len(events.obstacle_collisions) == 2

        assert all(
            runner.penalty is not None
            for runner in state.runners
        )


# ============================================================
# Apple collection
# ============================================================


class TestAppleCollection:

    def test_runner_collects_apple(self, solo) -> None:
        state = solo.state

        runner = replace(
            state.runners[0],
            position=Vector2(100.0, 120.0),
        )

        apple = Apple(
            entity_id="test_apple",
            position=Vector2(128.0, 120.0),
            radius=CONFIG.physics.apple_radius,
        )

        solo._state = replace(
            state,
            runners=(runner,),
            apples=(apple,),
            obstacles=(),
        )

        state, events = solo.step(
            stay_actions(solo),
        )

        assert len(events.collected_apples) == 1

        assert (
            events.collected_apples[0].entity_id
            == runner.entity_id
        )

        assert state.apples == ()
        assert state.runners[0].boost is not None

        assert state.runners[0].boost.expires_at_tick == 151

        assert get_effective_speed(
            state.runners[0],
            state.tick,
            CONFIG.physics,
        ) == pytest.approx(337.5)

    def test_ghost_collects_apple(self, env) -> None:
        state = env.state

        apple = Apple(
            entity_id="test_apple",
            position=Vector2(
                state.ghost.x + 30.0,
                state.ghost.y,
            ),
            radius=CONFIG.physics.apple_radius,
        )

        env._state = replace(
            state,
            apples=(apple,),
            obstacles=(),
        )

        state, events = env.step(stay_actions(env))

        assert len(events.collected_apples) == 1

        assert (
            events.collected_apples[0].entity_id
            == "ghost_0"
        )

        assert state.ghost.boost is not None
        assert not state.apples

    def test_first_contact_wins_contested_apple(
        self,
        env,
    ) -> None:
        state = env.state

        first = replace(
            state.runners[0],
            position=Vector2(100.0, 100.0),
        )

        second = replace(
            state.runners[1],
            position=Vector2(101.0, 100.0),
        )

        ghost = replace(
            state.ghost,
            position=Vector2(20.0, 500.0),
        )

        apple = Apple(
            entity_id="test_apple",
            position=Vector2(129.0, 100.0),
            radius=CONFIG.physics.apple_radius,
        )

        env._state = replace(
            state,
            runners=(first, second),
            ghost=ghost,
            obstacles=(),
            apples=(apple,),
        )

        state, events = env.step(stay_actions(env))

        assert len(events.collected_apples) == 1

        assert (
            events.collected_apples[0].entity_id
            == second.entity_id
        )

        assert state.runners[0].boost is None
        assert state.runners[1].boost is not None

    @staticmethod
    def setup_tie(
        seed: int,
        reverse_runners: bool = False,
    ) -> GhostChaseEnvironment:
        env = GhostChaseEnvironment()

        state = env.reset(seed=seed)

        runners = tuple(
            replace(
                runner,
                position=Vector2(100.0, 100.0),
            )
            for runner in state.runners
        )

        if reverse_runners:
            runners = tuple(reversed(runners))

        ghost = replace(
            state.ghost,
            position=Vector2(20.0, 500.0),
        )

        apple = Apple(
            entity_id="test_apple",
            position=Vector2(128.0, 100.0),
            radius=CONFIG.physics.apple_radius,
        )

        env._state = replace(
            state,
            runners=runners,
            ghost=ghost,
            obstacles=(),
            apples=(apple,),
        )

        return env

    def test_simultaneous_collection_has_single_winner(
        self,
    ) -> None:
        env = self.setup_tie(seed=42)

        state, events = env.step(stay_actions(env))

        assert len(events.collected_apples) == 1

        assert sum(
            runner.boost is not None
            for runner in state.runners
        ) == 1

        assert not state.apples

    def test_tie_resolution_is_order_independent(
        self,
    ) -> None:
        first = self.setup_tie(
            seed=42,
            reverse_runners=False,
        )

        second = self.setup_tie(
            seed=42,
            reverse_runners=True,
        )

        _, first_events = first.step(
            stay_actions(first),
        )

        _, second_events = second.step(
            stay_actions(second),
        )

        assert first_events.collected_apples == (
            second_events.collected_apples
        )

    def test_tie_resolution_can_select_either_runner(
        self,
    ) -> None:
        winners = set()

        for seed in range(40):
            env = self.setup_tie(seed)

            _, events = env.step(stay_actions(env))

            winners.add(
                events.collected_apples[0].entity_id
            )

        assert winners == {
            "runner_0",
            "runner_1",
        }


# ============================================================
# Capture resolution
# ============================================================


class TestCaptureResolution:

    def test_earliest_capture_terminates_match(
        self,
        env,
    ) -> None:
        setup_capture(env)

        state, events = env.step(stay_actions(env))

        assert state.is_finished

        assert state.result.reason is (
            TerminationReason.CAPTURE
        )

        assert events.captured_runner_ids == (
            "runner_0",
        )

        assert not state.runners[0].alive
        assert state.runners[1].alive

        assert state.result.outcome_for_runner(
            "runner_0",
        ) is RunnerOutcome.LOSS

        assert state.result.outcome_for_runner(
            "runner_1",
        ) is RunnerOutcome.WIN

    def test_second_runner_can_be_captured_first(
        self,
        env,
    ) -> None:
        setup_capture(
            env,
            first_x=134.75,
            second_x=134.25,
        )

        state, events = env.step(stay_actions(env))

        assert events.captured_runner_ids == (
            "runner_1",
        )

        assert state.result.winning_runner_ids == (
            "runner_0",
        )

    def test_simultaneous_capture_is_draw(self, env) -> None:
        setup_capture(
            env,
            first_x=134.25,
            second_x=134.25,
        )

        state, events = env.step(stay_actions(env))

        assert state.result.is_draw

        assert set(events.captured_runner_ids) == {
            "runner_0",
            "runner_1",
        }

        assert not state.active_runners

    def test_terminal_position_stops_at_first_capture(
        self,
        env,
    ) -> None:
        setup_capture(env)

        previous = env.state

        state, events = env.step(stay_actions(env))

        fraction = events.capture_fraction

        assert fraction is not None
        assert 0.0 < fraction < 1.0

        expected_x = (
            previous.ghost.x
            + CONFIG.physics.ghost_base_speed * CONFIG.physics.apple_speed_multiplier
            * CONFIG.game.delta_time
            * fraction
        )

        assert state.ghost.x == pytest.approx(
            expected_x,
        )

        assert state.ghost.position.distance_to(
            state.runners[0].position,
        ) == pytest.approx(
            state.ghost.capture_radius
            + state.runners[0].radius
        )

    def test_apple_after_capture_is_ignored(
        self,
        env,
    ) -> None:
        apple = Apple(
            entity_id="late_apple",
            position=Vector2(161.25, 360.0),
            radius=10.0,
        )

        setup_capture(
            env,
            second_x=400.0,
            apples=(apple,),
        )

        state, events = env.step(stay_actions(env))

        assert state.is_finished
        assert not events.collected_apples

        assert apple in state.apples

    def test_apple_before_capture_is_processed(
        self,
        env,
    ) -> None:
        apple = Apple(
            entity_id="early_apple",
            position=Vector2(160.5, 360.0),
            radius=10.0,
        )

        setup_capture(
            env,
            second_x=400.0,
            apples=(apple,),
        )

        state, events = env.step(stay_actions(env))

        assert state.is_finished
        assert len(events.collected_apples) == 1

        assert (
            events.collected_apples[0].fraction
            < events.capture_fraction
        )

        assert apple not in state.apples

    def test_obstacle_after_capture_is_ignored(
        self,
        env,
    ) -> None:
        obstacle = Obstacle(
            entity_id="late_obstacle",
            position=Vector2(151.25, 340.0),
            width=20.0,
            height=40.0,
        )

        setup_capture(
            env,
            second_x=400.0,
            obstacles=(obstacle,),
        )

        state, events = env.step(stay_actions(env))

        assert state.is_finished
        assert not events.obstacle_collisions

    def test_capture_has_priority_over_simultaneous_apple(
        self,
        env,
    ) -> None:
        apple = Apple(
            entity_id="simultaneous_apple",
            position=Vector2(134.0, 360.0),
            radius=10.0,
        )

        setup_capture(
            env,
            first_x=134.0,
            second_x=400.0,
            apples=(apple,),
        )

        state, events = env.step(stay_actions(env))

        assert state.is_finished
        assert events.capture_fraction == 0.0
        assert not events.collected_apples

    def test_capture_has_priority_over_timeout(
        self,
        env,
    ) -> None:
        setup_capture(
            env,
            tick=CONFIG.game.match_duration_ticks - 1,
        )

        state, _ = env.step(stay_actions(env))

        assert state.result.reason is (
            TerminationReason.CAPTURE
        )


# ============================================================
# Modifier expiration
# ============================================================


class TestModifierEvents:

    def test_boost_expiration_event(self, solo) -> None:
        state = solo.state

        runner = replace(
            state.runners[0],
            boost=SpeedModifier(1.35, 1),
        )

        solo._state = replace(
            state,
            runners=(runner,),
        )

        updated, events = solo.step(
            stay_actions(solo),
        )

        assert updated.runners[0].boost is None

        assert len(events.expired_modifiers) == 1

        event = events.expired_modifiers[0]

        assert event.entity_id == runner.entity_id
        assert event.modifier == "boost"

    def test_penalty_expiration_event(self, solo) -> None:
        state = solo.state

        runner = replace(
            state.runners[0],
            penalty=SpeedModifier(0.60, 1),
        )

        solo._state = replace(
            state,
            runners=(runner,),
        )

        updated, events = solo.step(
            stay_actions(solo),
        )

        assert updated.runners[0].penalty is None

        assert len(events.expired_modifiers) == 1

        assert (
            events.expired_modifiers[0].modifier
            == "penalty"
        )


# ============================================================
# Match lifecycle
# ============================================================


class TestMatchLifecycle:

    def test_timeout(self) -> None:
        env = GhostChaseEnvironment(
            short_config(),
            runner_count=1,
            include_ghost=False,
        )

        env.reset(seed=42)

        for _ in range(60):
            env.step(stay_actions(env))

        assert env.is_terminated()

        assert env.get_result().reason is (
            TerminationReason.TIMEOUT
        )

        assert env.state.tick == 60
        assert env.state.elapsed_seconds == 1.0

    def test_both_runners_win_on_timeout(self) -> None:
        env = GhostChaseEnvironment(short_config())

        env.reset(seed=42)

        for _ in range(60):
            env.step(stay_actions(env))

        result = env.get_result()

        assert result.winning_runner_ids == (
            "runner_0",
            "runner_1",
        )

        assert result.ghost_succeeded is False

    def test_cannot_step_terminated_match(self, env) -> None:
        env.abort()

        with pytest.raises(RuntimeError):
            env.step({})

    def test_abort(self, env) -> None:
        env.step(stay_actions(env))

        state = env.abort()

        assert state.is_finished

        assert state.result.reason is (
            TerminationReason.ABORTED
        )

        assert state.result.winning_runner_ids == ()
        assert state.tick == 1

        assert env.active_entity_ids == ()

    def test_abort_is_idempotent(self, env) -> None:
        first = env.abort()
        second = env.abort()

        assert first is second

    def test_reset_terminated_match(self, env) -> None:
        env.abort()

        state = env.reset(seed=1337)

        assert state.tick == 0
        assert not state.is_finished

        assert all(
            runner.alive
            for runner in state.runners
        )


# ============================================================
# Dynamic world management
# ============================================================


class TestWorldManagement:

    def test_world_expands_as_runner_advances(
        self,
        solo,
    ) -> None:
        initial_right = max(
            obstacle.right
            for obstacle in solo.state.obstacles
        )

        for _ in range(300):
            solo.step(stay_actions(solo))

        current_right = max(
            obstacle.right
            for obstacle in solo.state.obstacles
        )

        assert current_right > initial_right

    def test_cleanup_respects_trailing_ghost(
        self,
        env,
    ) -> None:
        state = env.state

        first = replace(
            state.runners[0],
            position=Vector2(1000.0, 300.0),
            penalized_obstacle_ids=frozenset({
                "old_obstacle",
                "retained_obstacle",
            }),
        )

        second = replace(
            state.runners[1],
            position=Vector2(1500.0, 400.0),
        )

        ghost = replace(
            state.ghost,
            position=Vector2(700.0, 360.0),
        )

        old_obstacle = Obstacle(
            entity_id="old_obstacle",
            position=Vector2(100.0, 100.0),
            width=30.0,
            height=100.0,
        )

        retained_obstacle = Obstacle(
            entity_id="retained_obstacle",
            position=Vector2(500.0, 100.0),
            width=30.0,
            height=100.0,
        )

        env._state = replace(
            state,
            runners=(first, second),
            ghost=ghost,
            obstacles=(
                old_obstacle,
                retained_obstacle,
            ),
            apples=(),
        )

        state, _ = env.step(stay_actions(env))

        obstacle_ids = {
            obstacle.entity_id
            for obstacle in state.obstacles
        }

        assert "old_obstacle" not in obstacle_ids
        assert "retained_obstacle" in obstacle_ids

        assert state.runners[0].penalized_obstacle_ids == (
            frozenset({"retained_obstacle"})
        )

    def test_consumed_apples_removed(self, solo) -> None:
        state = solo.state

        apple = Apple(
            entity_id="consumed_apple",
            position=state.runners[0].position,
            radius=10.0,
            consumed=True,
        )

        solo._state = replace(
            state,
            apples=(apple,),
        )

        state, events = solo.step(
            stay_actions(solo),
        )

        assert not state.apples
        assert not events.collected_apples

    def test_world_object_count_remains_bounded(
        self,
        solo,
    ) -> None:
        max_obstacles = 0
        max_apples = 0

        while not solo.is_terminated():
            state, _ = solo.step(
                stay_actions(solo),
            )

            max_obstacles = max(
                max_obstacles,
                len(state.obstacles),
            )

            max_apples = max(
                max_apples,
                len(state.apples),
            )

        # Conservative bounds for the default one-runner
        # configuration.
        assert max_obstacles < 40
        assert max_apples < 40


# ============================================================
# Observations
# ============================================================


class TestObservations:

    def test_runner_observation(self, env) -> None:
        observation = env.get_observation("runner_0")

        assert observation.entity.entity_id == "runner_0"

        assert len(observation.other_runners) == 1

        assert (
            observation.other_runners[0].entity_id
            == "runner_1"
        )

        assert observation.ghost is not None

        assert observation.remaining_seconds == 60.0

    def test_ghost_observation(self, env) -> None:
        observation = env.get_observation("ghost_0")

        assert observation.entity.entity_id == "ghost_0"

        assert len(observation.other_runners) == 2

        # The ghost is already represented by entity.
        assert observation.ghost is None

    def test_runner_only_observation(self, solo) -> None:
        observation = solo.get_observation("runner_0")

        assert observation.other_runners == ()
        assert observation.ghost is None

    def test_observation_updates_after_step(self, env) -> None:
        env.step(stay_actions(env))

        observation = env.get_observation("runner_0")

        assert observation.tick == 1

        assert observation.remaining_seconds == (
            pytest.approx(
                60.0 - CONFIG.game.delta_time
            )
        )

    def test_observation_is_immutable(self, env) -> None:
        observation = env.get_observation("runner_0")

        with pytest.raises(FrozenInstanceError):
            observation.tick = 100

    def test_unknown_entity_observation(self, env) -> None:
        with pytest.raises(KeyError):
            env.get_observation("unknown")
