"""Interactive keyboard gameplay and application lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from src.graphics_engine import GraphicsEngine
from src.config import (
    Config,
    Difficulty,
    create_config,
)
from src.environment import (
    Action,
    GameState,
    GhostChaseEnvironment,
    StepEvents,
)
from .controllers import (
    Controller,
    ScriptedGhostController,
    ScriptedRunnerController,
)
import math


# Application states
class AppState(Enum):
    MAIN_MENU = auto()
    COUNTDOWN = auto()
    HUMAN_PLAYING = auto()
    PAUSED = auto()
    GAME_OVER = auto()
    EXIT = auto()


class GameMode(str, Enum):
    COMPETITIVE = "competitive"
    SOLO = "solo"


# Fixed timestep scheduling
@dataclass(slots=True)
class FixedStepClock:
    """
    Convert elapsed real time into fixed simulation ticks.

    The simulation timestep remains independent of
    the rendering frame rate.
    """

    delta_time: float

    # Prevent excessively large catch-up loops after
    # a suspended window or system slowdown.
    max_frame_time: float = 0.25

    accumulator: float = field(
        default=0.0,
        init=False,
    )

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.delta_time)
            or self.delta_time <= 0.0
        ):
            raise ValueError(
                "delta_time must be finite and positive."
            )

        if (
            not math.isfinite(self.max_frame_time)
            or self.max_frame_time <= 0.0
        ):
            raise ValueError(
                "max_frame_time must be finite and positive."
            )

        if self.max_frame_time < self.delta_time:
            raise ValueError(
                "max_frame_time cannot be smaller than delta_time."
            )

    def reset(self) -> None:
        self.accumulator = 0.0

    def consume(self, elapsed_seconds: float) -> int:
        """
        Return the number of simulation ticks to execute.

        Fractional time remains in the accumulator for
        the following rendering frame.
        """

        if (
            not math.isfinite(elapsed_seconds)
            or elapsed_seconds < 0.0
        ):
            raise ValueError(
                "Elapsed time must be finite and non-negative."
            )

        self.accumulator += min(
            elapsed_seconds,
            self.max_frame_time,
        )

        ticks = int(
            (self.accumulator + 1e-12)
            / self.delta_time
        )

        self.accumulator = max(
            0.0,
            self.accumulator - ticks * self.delta_time,
        )

        return ticks


# Keyboard controls
def keyboard_action(
    up_pressed: bool,
    down_pressed: bool,
) -> Action:
    """
    Translate keyboard input into a simulation action.

    Pressing opposite directions simultaneously
    produces a neutral action.
    """

    if up_pressed == down_pressed:
        return Action.STAY

    if up_pressed:
        return Action.MOVE_UP

    return Action.MOVE_DOWN


# Match orchestration
class MatchSession:
    """
    Coordinate a human controller and scripted opponents.

    The session is independent of Pygame. It can be
    tested and executed without a graphical window.
    """

    HUMAN_ID = "runner_0"

    def __init__(
        self,
        config: Config,
        mode: GameMode,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.mode = GameMode(mode)
        self.seed = seed

        runner_count = (
            2
            if self.mode is GameMode.COMPETITIVE
            else 1
        )

        self.environment = GhostChaseEnvironment(
            config,
            runner_count=runner_count,
            include_ghost=True,
        )

        self.controllers: dict[str, Controller] = {
            "ghost_0": ScriptedGhostController(config),
        }

        if runner_count == 2:
            self.controllers["runner_1"] = (
                ScriptedRunnerController(config)
            )

        self._actions: dict[str, Action] = {}

        self.reset()

    @property
    def state(self) -> GameState:
        return self.environment.state

    @property
    def is_finished(self) -> bool:
        return self.environment.is_terminated()

    def reset(self) -> GameState:
        """Restart the match using its original seed."""

        state = self.environment.reset(
            seed=self.seed
        )

        self._actions.clear()

        return state

    def abort(self) -> GameState:
        return self.environment.abort()

    def _collect_actions(
        self,
        human_action: Action,
    ) -> dict[str, Action]:
        actions = {
            self.HUMAN_ID: human_action,
        }

        for entity_id, controller in (
            self.controllers.items()
        ):
            observation = (
                self.environment.get_observation(
                    entity_id
                )
            )

            actions[entity_id] = (
                controller.select_action(observation)
            )

        return actions

    def step(
        self,
        human_action: Action,
    ) -> tuple[GameState, StepEvents]:
        """
        Advance exactly one simulation tick.

        Controller decisions are refreshed at the
        configured decision frequency and repeated
        between decision boundaries.
        """

        if not isinstance(human_action, Action):
            raise ValueError(
                "Invalid human movement action."
            )

        if self.is_finished:
            raise RuntimeError(
                "Cannot step a finished match."
            )

        ticks_per_decision = (
            self.config.game.ticks_per_decision
        )

        decision_boundary = (
            self.state.tick % ticks_per_decision == 0
        )

        if not self._actions or decision_boundary:
            self._actions = self._collect_actions(
                human_action,
            )

        return self.environment.step(
            self._actions
        )


# Interactive application
def run_game(
    *,
    difficulty: Difficulty | str = Difficulty.NORMAL,
    seed: int = 42,
) -> int:
    """Run the graphical Ghost Chase application."""
    import pygame

    difficulties = tuple(Difficulty)
    modes = tuple(GameMode)

    selected_mode = GameMode.COMPETITIVE

    selected_difficulty = Difficulty(difficulty)

    app_state = AppState.MAIN_MENU

    resume_state = AppState.HUMAN_PLAYING

    session: MatchSession | None = None

    countdown = 0.0

    next_seed = seed

    config = create_config(
        selected_difficulty
    )

    simulation_clock = FixedStepClock(
        config.game.delta_time
    )

    with GraphicsEngine(config) as gfx:

        def start_match(
            match_seed: int,
        ) -> None:
            nonlocal session
            nonlocal simulation_clock
            nonlocal countdown
            nonlocal app_state

            match_config = create_config(
                selected_difficulty
            )

            session = MatchSession(
                match_config,
                selected_mode,
                seed=match_seed,
            )

            # Difficulty presets use the same graphics
            # settings and world height. Update the
            # renderer's match-specific configuration.
            gfx.config = match_config

            simulation_clock = FixedStepClock(
                match_config.game.delta_time
            )

            gfx.reset_camera(
                session.state,
                session.HUMAN_ID,
            )

            countdown = float(
                match_config.game.countdown_seconds
            )

            app_state = (
                AppState.COUNTDOWN
                if countdown > 0.0
                else AppState.HUMAN_PLAYING
            )

        def return_to_menu() -> None:
            nonlocal session
            nonlocal app_state

            if (
                session is not None
                and not session.is_finished
            ):
                session.abort()

            session = None

            simulation_clock.reset()

            app_state = AppState.MAIN_MENU

        while app_state is not AppState.EXIT:
            frame_dt = gfx.tick()

            previous_app_state = app_state

            # ------------------------------------------------
            # 1. Process application events.
            # ------------------------------------------------

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    app_state = AppState.EXIT
                    break

                if (
                    event.type == pygame.WINDOWFOCUSLOST
                    and app_state in (
                        AppState.COUNTDOWN,
                        AppState.HUMAN_PLAYING,
                    )
                ):
                    resume_state = app_state
                    app_state = AppState.PAUSED

                    simulation_clock.reset()
                    continue

                if event.type != pygame.KEYDOWN:
                    continue

                key = event.key

                if app_state is AppState.MAIN_MENU:

                    if key == pygame.K_ESCAPE:
                        app_state = AppState.EXIT
                        break

                    if key in (
                        pygame.K_UP,
                        pygame.K_w,
                        pygame.K_DOWN,
                        pygame.K_s,
                    ):
                        offset = (
                            -1
                            if key in (
                                pygame.K_UP,
                                pygame.K_w,
                            )
                            else 1
                        )

                        index = modes.index(
                            selected_mode
                        )

                        selected_mode = modes[
                            (index + offset) % len(modes)
                        ]

                    elif key in (
                        pygame.K_LEFT,
                        pygame.K_RIGHT,
                    ):
                        offset = (
                            -1
                            if key == pygame.K_LEFT
                            else 1
                        )

                        index = difficulties.index(
                            selected_difficulty
                        )

                        selected_difficulty = difficulties[
                            (index + offset)
                            % len(difficulties)
                        ]

                    elif key in (
                        pygame.K_RETURN,
                        pygame.K_KP_ENTER,
                        pygame.K_SPACE,
                    ):
                        start_match(next_seed)

                        # A newly selected match gets a
                        # new deterministic world seed.
                        next_seed = (
                            next_seed + 1
                        ) % (2**32)

                elif app_state in (
                    AppState.COUNTDOWN,
                    AppState.HUMAN_PLAYING,
                ):
                    if key == pygame.K_ESCAPE:
                        return_to_menu()

                    elif key == pygame.K_p:
                        resume_state = app_state
                        app_state = AppState.PAUSED

                        simulation_clock.reset()

                elif app_state is AppState.PAUSED:

                    if key == pygame.K_p:
                        simulation_clock.reset()

                        app_state = resume_state

                    elif key == pygame.K_ESCAPE:
                        return_to_menu()

                    elif key == pygame.K_r:
                        assert session is not None

                        start_match(session.seed)

                elif app_state is AppState.GAME_OVER:

                    if key == pygame.K_ESCAPE:
                        return_to_menu()

                    elif key in (
                        pygame.K_r,
                        pygame.K_RETURN,
                        pygame.K_KP_ENTER,
                    ):
                        assert session is not None

                        start_match(session.seed)

            if app_state is AppState.EXIT:
                break

            # Do not charge elapsed time from the previous
            # application state to a newly entered state.
            if app_state is not previous_app_state:
                frame_dt = 0.0

            # ------------------------------------------------
            # 2. Update the simulation.
            # ------------------------------------------------

            if app_state is AppState.COUNTDOWN:
                countdown = max(
                    0.0,
                    countdown - frame_dt,
                )

                if countdown <= 0.0:
                    simulation_clock.reset()

                    app_state = (
                        AppState.HUMAN_PLAYING
                    )

            elif app_state is AppState.HUMAN_PLAYING:
                assert session is not None

                keys = pygame.key.get_pressed()

                action = keyboard_action(
                    up_pressed=(
                        keys[pygame.K_UP]
                        or keys[pygame.K_w]
                    ),
                    down_pressed=(
                        keys[pygame.K_DOWN]
                        or keys[pygame.K_s]
                    ),
                )

                ticks = simulation_clock.consume(
                    frame_dt
                )

                for _ in range(ticks):
                    session.step(action)

                    if session.is_finished:
                        simulation_clock.reset()

                        app_state = AppState.GAME_OVER
                        break

            # No simulation ticks are executed in the
            # menu, countdown, paused or game-over states.

            # ------------------------------------------------
            # 3. Render the current application state.
            # ------------------------------------------------

            if app_state is AppState.MAIN_MENU:
                gfx.draw_menu(
                    selected_mode.value,
                    selected_difficulty.value,
                )

            else:
                assert session is not None

                gfx.draw_match(
                    session.state,
                    session.HUMAN_ID,
                    dt=(
                        min(frame_dt, 0.25)
                        if app_state is AppState.HUMAN_PLAYING
                        else 0.0
                    ),
                    countdown=(
                        countdown
                        if app_state is AppState.COUNTDOWN
                        else None
                    ),
                    paused=(
                        app_state is AppState.PAUSED
                    ),
                )

            gfx.present()

        # Ensure an unfinished match is marked aborted.
        if (
            session is not None
            and not session.is_finished
        ):
            session.abort()

    return 0
