"""Tests for keyboard gameplay, controllers and rendering."""

from dataclasses import replace

import pytest

from src.config import DEFAULT_CONFIG

from src.environment import (
    Action,
    Obstacle,
    RunnerOutcome,
    TerminationReason,
    Vector2,
)

from src.game_modes import (
    FixedStepClock,
    GameMode,
    MatchSession,
    ScriptedGhostController,
    ScriptedRunnerController,
    action_towards,
    keyboard_action,
)

from src.graphics_engine import Camera

from src.main import build_parser


CONFIG = DEFAULT_CONFIG
DT = CONFIG.game.delta_time


# ============================================================
# Keyboard controls
# ============================================================


@pytest.mark.parametrize(
    ("up", "down", "expected"),
    [
        (False, False, Action.STAY),
        (True, False, Action.MOVE_UP),
        (False, True, Action.MOVE_DOWN),
        (True, True, Action.STAY),
    ],
)
def test_keyboard_action(
    up,
    down,
    expected,
) -> None:
    assert keyboard_action(
        up_pressed=up,
        down_pressed=down,
    ) is expected


@pytest.mark.parametrize(
    ("current", "target", "expected"),
    [
        (100.0, 50.0, Action.MOVE_UP),
        (100.0, 150.0, Action.MOVE_DOWN),
        (100.0, 100.0, Action.STAY),
        (100.0, 105.0, Action.STAY),
        (100.0, 95.0, Action.STAY),
        (100.0, 110.0, Action.STAY),
    ],
)
def test_action_towards(
    current,
    target,
    expected,
) -> None:
    assert action_towards(
        current_y=current,
        target_y=target,
        dead_zone=10.0,
    ) is expected


# ============================================================
# Fixed timestep scheduling
# ============================================================


class TestFixedStepClock:

    def test_single_tick(self) -> None:
        clock = FixedStepClock(DT)

        assert clock.consume(DT) == 1

    def test_multiple_ticks(self) -> None:
        clock = FixedStepClock(DT)

        assert clock.consume(DT * 3) == 3

    def test_fractional_ticks_accumulate(self) -> None:
        clock = FixedStepClock(DT)

        assert clock.consume(DT / 2) == 0
        assert clock.consume(DT / 2) == 1

    def test_reset_discards_accumulated_time(self) -> None:
        clock = FixedStepClock(DT)

        clock.consume(DT / 2)

        clock.reset()

        assert clock.accumulator == 0.0
        assert clock.consume(DT / 2) == 0

    @pytest.mark.parametrize(
        "render_fps",
        [30, 60, 120, 144, 240],
    )
    def test_simulation_independent_of_render_fps(
        self,
        render_fps,
    ) -> None:
        clock = FixedStepClock(DT)

        ticks = sum(
            clock.consume(1.0 / render_fps)
            for _ in range(render_fps)
        )

        assert ticks == CONFIG.game.simulation_hz

    def test_variable_render_frame_times(self) -> None:
        clock = FixedStepClock(DT)

        durations = [
            DT / 2,
            DT * 2,
            DT / 2,
            DT * 3,
        ]

        assert sum(
            clock.consume(duration)
            for duration in durations
        ) == 6

    def test_large_frame_time_is_limited(self) -> None:
        clock = FixedStepClock(
            DT,
            max_frame_time=0.25,
        )

        assert clock.consume(10.0) == 15

    @pytest.mark.parametrize(
        "value",
        [-1.0, float("nan"), float("inf")],
    )
    def test_invalid_elapsed_time(
        self,
        value,
    ) -> None:
        clock = FixedStepClock(DT)

        with pytest.raises(ValueError):
            clock.consume(value)

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, float("nan"), float("inf")],
    )
    def test_invalid_timestep(
        self,
        value,
    ) -> None:
        with pytest.raises(ValueError):
            FixedStepClock(value)


# ============================================================
# Camera
# ============================================================


class TestCamera:

    def test_initial_position(self) -> None:
        camera = Camera()

        camera.reset(
            target_x=500.0,
            visible_width=1000.0,
            anchor=0.25,
        )

        assert camera.x == 250.0

    def test_camera_does_not_move_before_world_start(
        self,
    ) -> None:
        camera = Camera()

        camera.reset(
            target_x=100.0,
            visible_width=1000.0,
            anchor=0.25,
        )

        assert camera.x == 0.0

    def test_camera_follows_target(self) -> None:
        camera = Camera()

        camera.update(
            target_x=1000.0,
            visible_width=1000.0,
            anchor=0.25,
            smoothing=0.12,
            dt=DT,
        )

        assert 0.0 < camera.x < 750.0

    def test_camera_is_frozen_without_elapsed_time(
        self,
    ) -> None:
        camera = Camera(x=100.0)

        camera.update(
            target_x=1000.0,
            visible_width=1000.0,
            anchor=0.25,
            smoothing=0.12,
            dt=0.0,
        )

        assert camera.x == 100.0

    def test_smoothing_independent_of_render_fps(
        self,
    ) -> None:
        first = Camera()
        second = Camera()

        for _ in range(30):
            first.update(
                target_x=1000.0,
                visible_width=1000.0,
                anchor=0.25,
                smoothing=0.12,
                dt=1.0 / 30.0,
            )

        for _ in range(120):
            second.update(
                target_x=1000.0,
                visible_width=1000.0,
                anchor=0.25,
                smoothing=0.12,
                dt=1.0 / 120.0,
            )

        assert first.x == pytest.approx(
            second.x
        )


# ============================================================
# Scripted controllers
# ============================================================


class TestScriptedGhost:

    def test_pursues_runner_above(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        observation = (
            session.environment.get_observation(
                "ghost_0"
            )
        )

        runner = replace(
            observation.other_runners[0],
            position=Vector2(400.0, 100.0),
            velocity=Vector2(250.0, 0.0),
        )

        observation = replace(
            observation,
            other_runners=(runner,),
        )

        controller = ScriptedGhostController(CONFIG)

        assert controller.select_action(
            observation
        ) is Action.MOVE_UP

    def test_pursues_runner_below(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        observation = (
            session.environment.get_observation(
                "ghost_0"
            )
        )

        runner = replace(
            observation.other_runners[0],
            position=Vector2(400.0, 600.0),
            velocity=Vector2(250.0, 0.0),
        )

        observation = replace(
            observation,
            other_runners=(runner,),
        )

        controller = ScriptedGhostController(CONFIG)

        assert controller.select_action(
            observation
        ) is Action.MOVE_DOWN

    def test_no_available_target(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        observation = (
            session.environment.get_observation(
                "ghost_0"
            )
        )

        observation = replace(
            observation,
            other_runners=(),
        )

        controller = ScriptedGhostController(CONFIG)

        assert controller.select_action(
            observation
        ) is Action.STAY

    def test_target_selection_order_independence(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=42,
        )

        observation = (
            session.environment.get_observation(
                "ghost_0"
            )
        )

        reversed_observation = replace(
            observation,
            other_runners=tuple(
                reversed(
                    observation.other_runners
                )
            ),
        )

        controller = ScriptedGhostController(CONFIG)

        assert controller.select_action(
            observation
        ) is controller.select_action(
            reversed_observation
        )


class TestScriptedRunner:

    def test_passage_navigation(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        observation = (
            session.environment.get_observation(
                "runner_0"
            )
        )

        obstacle = Obstacle(
            entity_id="test_obstacle",
            position=Vector2(500.0, 300.0),
            width=40.0,
            height=120.0,
        )

        observation = replace(
            observation,
            obstacles=(obstacle,),
            apples=(),
        )

        controller = ScriptedRunnerController(CONFIG)

        action = controller.select_action(
            observation
        )

        assert action in (
            Action.MOVE_UP,
            Action.MOVE_DOWN,
        )

    def test_stays_centered_in_empty_world(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        observation = (
            session.environment.get_observation(
                "runner_0"
            )
        )

        observation = replace(
            observation,
            obstacles=(),
            apples=(),
        )

        controller = ScriptedRunnerController(CONFIG)

        assert controller.select_action(
            observation
        ) is Action.STAY

    def test_safe_intervals_include_runner_clearance(
        self,
    ) -> None:
        obstacle = Obstacle(
            entity_id="test_obstacle",
            position=Vector2(500.0, 200.0),
            width=40.0,
            height=100.0,
        )

        intervals = (
            ScriptedRunnerController._safe_intervals(
                obstacles=(obstacle,),
                world_height=720.0,
                radius=16.0,
                margin=4.0,
            )
        )

        assert intervals == (
            (20.0, 180.0),
            (320.0, 700.0),
        )


# ============================================================
# Match sessions
# ============================================================


class TestMatchSession:

    def test_solo_mode(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        assert len(session.state.runners) == 1
        assert session.state.ghost is not None

        assert set(session.controllers) == {
            "ghost_0",
        }

    def test_competitive_mode(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=42,
        )

        assert len(session.state.runners) == 2
        assert session.state.ghost is not None

        assert set(session.controllers) == {
            "runner_1",
            "ghost_0",
        }

    def test_human_identity(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=42,
        )

        assert session.HUMAN_ID == "runner_0"

    def test_step_advances_one_tick(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        state, events = session.step(Action.STAY)

        assert state.tick == 1
        assert events.tick == 1

    def test_human_movement(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        previous_y = (
            session.state.get_runner(
                session.HUMAN_ID
            ).y
        )

        state, _ = session.step(
            Action.MOVE_UP
        )

        assert state.get_runner(
            session.HUMAN_ID
        ).y < previous_y

    def test_action_repeated_until_decision_boundary(
        self,
    ) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        initial_y = session.state.runners[0].y

        session.step(Action.MOVE_UP)

        # These actions occur before the next decision
        # boundary and must not replace the held action.
        for _ in range(
            CONFIG.game.ticks_per_decision - 1
        ):
            session.step(Action.MOVE_DOWN)

        expected = (
            initial_y
            - CONFIG.physics.runner_vertical_speed
            * DT
            * CONFIG.game.ticks_per_decision
        )

        assert session.state.runners[0].y == (
            pytest.approx(expected)
        )

        # The next decision boundary permits a new action.
        session.step(Action.MOVE_DOWN)

        assert session.state.runners[0].y > expected

    def test_reset_reproduces_initial_state(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=1337,
        )

        initial = session.state

        for _ in range(100):
            if session.is_finished:
                break

            session.step(Action.MOVE_UP)

        assert session.reset() == initial

    def test_reset_clears_held_actions(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        session.step(Action.MOVE_UP)

        session.reset()

        initial_y = session.state.runners[0].y

        session.step(Action.MOVE_DOWN)

        assert session.state.runners[0].y > initial_y

    def test_abort(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=42,
        )

        state = session.abort()

        assert session.is_finished

        assert state.result.reason is (
            TerminationReason.ABORTED
        )

    def test_step_after_termination(self) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        session.abort()

        with pytest.raises(RuntimeError):
            session.step(Action.STAY)

    @pytest.mark.parametrize(
        "mode",
        list(GameMode),
    )
    def test_complete_match(self, mode) -> None:
        config = replace(
            CONFIG,
            game=replace(
                CONFIG.game,
                match_duration_seconds=1,
            ),
        )

        session = MatchSession(
            config,
            mode,
            seed=42,
        )

        while not session.is_finished:
            session.step(Action.STAY)

        assert session.state.tick == 60

        assert session.state.result.reason is (
            TerminationReason.TIMEOUT
        )

        assert session.state.result.outcome_for_runner(
            session.HUMAN_ID
        ) is RunnerOutcome.WIN

    def test_identical_sessions_are_deterministic(self) -> None:
        first = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=42,
        )

        second = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=42,
        )

        for index in range(300):
            if first.is_finished:
                assert second.is_finished
                break

            action = Action(index % len(Action))

            assert first.step(action) == (
                second.step(action)
            )


# ============================================================
# CLI
# ============================================================


class TestGameplayArguments:

    def test_play_disabled_by_default(self) -> None:
        args = build_parser().parse_args([])

        assert args.play is False

    def test_play_argument(self) -> None:
        args = build_parser().parse_args(
            ["--play"]
        )

        assert args.play is True

    def test_difficulty_argument(self) -> None:
        args = build_parser().parse_args(
            ["--play", "--difficulty", "hard"]
        )

        assert args.difficulty == "hard"

    def test_invalid_difficulty(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(
                ["--difficulty", "invalid"]
            )


# ============================================================
# Headless Pygame smoke tests
# ============================================================


@pytest.fixture
def graphics(monkeypatch):
    # These variables must be set before initializing
    # Pygame's display subsystem.
    monkeypatch.setenv(
        "SDL_VIDEODRIVER",
        "dummy",
    )

    monkeypatch.setenv(
        "SDL_AUDIODRIVER",
        "dummy",
    )

    from src.graphics_engine import GraphicsEngine

    with GraphicsEngine(CONFIG) as gfx:
        yield gfx


class TestRendering:

    def test_main_menu_rendering(
        self,
        graphics,
    ) -> None:
        graphics.draw_menu(
            selected_mode="competitive",
            difficulty="normal",
        )

        graphics.present()

    @pytest.mark.parametrize(
        "mode",
        list(GameMode),
    )
    def test_match_rendering(
        self,
        graphics,
        mode,
    ) -> None:
        session = MatchSession(
            CONFIG,
            mode,
            seed=42,
        )

        graphics.reset_camera(
            session.state,
            session.HUMAN_ID,
        )

        graphics.draw_match(
            session.state,
            session.HUMAN_ID,
            dt=DT,
        )

        graphics.present()

    def test_countdown_rendering(
        self,
        graphics,
    ) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=42,
        )

        graphics.draw_match(
            session.state,
            session.HUMAN_ID,
            countdown=3.0,
        )

        graphics.present()

    def test_pause_overlay(
        self,
        graphics,
    ) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.SOLO,
            seed=42,
        )

        graphics.draw_match(
            session.state,
            session.HUMAN_ID,
            paused=True,
        )

        graphics.present()

    def test_game_over_rendering(
        self,
        graphics,
    ) -> None:
        config = replace(
            CONFIG,
            game=replace(
                CONFIG.game,
                match_duration_seconds=1,
            ),
        )

        session = MatchSession(
            config,
            GameMode.SOLO,
            seed=42,
        )

        while not session.is_finished:
            session.step(Action.STAY)

        graphics.config = config

        graphics.draw_match(
            session.state,
            session.HUMAN_ID,
        )

        graphics.present()

    def test_world_coordinate_conversion(
        self,
        graphics,
    ) -> None:
        graphics.camera.x = 100.0

        x, y = graphics.world_to_screen(
            100.0,
            0.0,
        )

        assert x == 0
        assert y == 0

        _, bottom = graphics.world_to_screen(
            100.0,
            CONFIG.world.height,
        )

        assert bottom == graphics.play_height

    def test_reverse_hud_trail_and_offscreen_indicators(self, graphics, monkeypatch):
        state = MatchSession(CONFIG, GameMode.SOLO, seed=42).state
        ghost = replace(state.ghost, position=Vector2(580, 400), velocity=Vector2(-120, 0))
        state = replace(state, ghost=ghost)
        labels = []
        monkeypatch.setattr(graphics, "_text", lambda label, *args, **kwargs: labels.append(label))
        graphics._draw_footer(state, "runner_0")
        assert "-120 u/s" in labels
        assert "REVERSE" in labels

        circles = []
        monkeypatch.setattr(graphics.pg.draw, "circle",
                            lambda surface, color, center, *args: circles.append(center))
        graphics._draw_entity(graphics.canvas, ghost, state, "runner_0")
        x, _ = graphics.world_to_screen(ghost.x, ghost.y)
        assert all(trail_x > x for trail_x, _ in circles[:4])
        assert len(circles) >= 4
        tips = []
        monkeypatch.setattr(graphics.pg.draw, "polygon",
                            lambda surface, color, points: tips.append(points[0][0]))
        for offscreen_x in (-100, 10000):
            offscreen = replace(ghost, position=Vector2(offscreen_x, ghost.y))
            graphics._draw_entity(graphics.canvas, offscreen, state, "runner_0")
        assert tips == [5, graphics.width - 5]

    def test_rendering_does_not_modify_simulation(
        self,
        graphics,
    ) -> None:
        session = MatchSession(
            CONFIG,
            GameMode.COMPETITIVE,
            seed=42,
        )

        previous = session.state

        graphics.draw_match(
            previous,
            session.HUMAN_ID,
            dt=DT,
        )

        graphics.present()

        assert session.state is previous
        assert session.state.tick == 0


def test_application_quits_cleanly(monkeypatch) -> None:
    monkeypatch.setenv(
        "SDL_VIDEODRIVER",
        "dummy",
    )

    monkeypatch.setenv(
        "SDL_AUDIODRIVER",
        "dummy",
    )

    import pygame

    from src.game_modes import run_game

    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [
            pygame.event.Event(
                pygame.QUIT
            )
        ],
    )

    assert run_game(seed=42) == 0

    assert not pygame.display.get_init()
    