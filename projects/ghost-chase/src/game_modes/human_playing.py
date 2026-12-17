"""Interactive keyboard gameplay and application lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from src.graphics_engine import GraphicsEngine
from src.config import (
    Config,
    Difficulty,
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
    SPECTATOR = "spectator"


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
    Coordinate held vertical actions from keyboard, scripted or frozen controllers.

    The session is independent of Pygame. It can be
    tested and executed without a graphical window.
    """

    HUMAN_ID = "runner_0"

    def __init__(
        self,
        config: Config,
        mode: GameMode,
        seed: int | None = None,
        *, runner=None, ghost=None,
    ) -> None:
        self.config = config
        self.mode = GameMode(mode)
        self.seed = seed

        runner_count = (
            2
            if self.mode is not GameMode.SOLO
            else 1
        )

        self.environment = GhostChaseEnvironment(
            config,
            runner_count=runner_count,
            include_ghost=True,
        )

        self.controllers: dict[str, Controller] = {
            "ghost_0": ghost or ScriptedGhostController(config),
        }

        if runner_count == 2:
            self.controllers["runner_1"] = (
                runner or ScriptedRunnerController(config)
            )

        if self.mode is GameMode.SPECTATOR:
            self.controllers["runner_0"] = self.controllers["runner_1"]

        self._actions: dict[str, Action] = {}

        self.reset()

    @property
    def state(self) -> GameState:
        return self.environment.state

    @property
    def is_finished(self) -> bool:
        return self.environment.is_terminated() or (
            self.mode is not GameMode.SPECTATOR and self.state.get_runner(self.HUMAN_ID).escaped)

    def reset(self) -> GameState:
        """Restart the match using its original seed."""

        state = self.environment.reset(
            seed=self.seed
        )

        self.stats = {r.entity_id: {"apples": 0, "obstacles": 0,
                      "closest_ghost": r.position.distance_to(state.ghost.position)} for r in state.runners}
        self._actions.clear()

        return state

    def abort(self) -> GameState:
        return self.state if self.is_finished else self.environment.abort()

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
            if entity_id not in self.environment.active_entity_ids:
                continue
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

        if self.state.door:
            active = self.environment.active_entity_ids
            self._actions = {k: v for k, v in self._actions.items() if k in active}
        state, events = self.environment.step(self._actions)
        for event in events.collected_apples:
            if event.entity_id in self.stats:
                self.stats[event.entity_id]["apples"] += 1
        for event in events.obstacle_collisions:
            self.stats[event.entity_id]["obstacles"] += 1
        for runner in state.runners:
            if not runner.escaped or runner.escaped_at >= state.tick - 1:
                stats = self.stats[runner.entity_id]
                stats["closest_ghost"] = min(stats["closest_ghost"], runner.position.distance_to(state.ghost.position))
        return state, events


# Interactive application
def run_game(
    *,
    difficulty=None,
    mode="competitive",
    profile="configs/club-fair.toml",
    duration=None,
    settings=(),
    runner_weights="models/release/runner.pt",
    ghost_weights="models/release/ghost.pt",
    scripted=False,
    runner_controller=None,
    ghost_controller=None,
    device="cpu",
    verify=False,
    playtest_log=None,
    seed: int = 42,
) -> int:
    """Run the graphical Ghost Chase application."""
    import pygame

    difficulties = tuple(Difficulty)
    modes = tuple(GameMode)

    from src.training.experiment import load, assignment
    from src.training.policies import match_policy

    overrides = (
        [("environment.match_duration_seconds", duration)]
        if duration is not None
        else []
    )
    overrides = [*(assignment(x) for x in settings), *overrides]
    if difficulty is not None:
        overrides.append(("environment.difficulty", difficulty))
    if scripted:
        overrides.extend((f"controllers.{role}", "scripted") for role in ("runner", "ghost"))
    for role, kind in (("runner", runner_controller), ("ghost", ghost_controller)):
        if kind is not None:
            overrides.append((f"controllers.{role}", kind))
    experiment = load(profile, overrides)
    kinds = experiment.controllers
    config = experiment.config
    selected_duration = config.game.match_duration_seconds
    selected_mode = GameMode(mode)
    selected_difficulty = config.difficulty

    app_state = AppState.MAIN_MENU

    resume_state = AppState.HUMAN_PLAYING

    session: MatchSession | None = None

    countdown = 0.0

    next_seed = seed

    simulation_clock = FixedStepClock(config.game.delta_time)

    with GraphicsEngine(config) as gfx:
        gfx.controller_label = f"Runner {kinds.runner} • Ghost {kinds.ghost}"
        recorded = False

        def record_match(*, abort=False):
            nonlocal recorded
            if session is None or recorded:
                return
            if abort:
                session.abort()
            if (
                not playtest_log
                or not session.is_finished
                or session.mode is GameMode.SPECTATOR
            ):
                return
            import json
            from pathlib import Path

            path = Path(playtest_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            result = session.state.result
            row = dict(
                mode=session.mode.value,
                seed=session.seed,
                difficulty=session.config.difficulty.value,
                limit=session.config.game.match_duration_seconds,
                seconds=result.elapsed_seconds if result else session.state.get_runner(session.HUMAN_ID).escaped_at / session.state.simulation_hz,
                human=result.outcome_for_runner(session.HUMAN_ID).value if result else "win",
                reason=session.state.reason_for(session.HUMAN_ID),
                captured=list(result.captured_runner_ids) if result else [],
                escaped={r.entity_id: r.escaped_at / session.state.simulation_hz for r in session.state.runners if r.escaped},
                escape_seconds=max(0, session.state.elapsed_seconds-session.config.game.match_duration_seconds),
                stats=session.stats,
                scripted=kinds.runner == kinds.ghost == "scripted",
                runner_controller=kinds.runner, ghost_controller=kinds.ghost,
                runner_weights=str(runner_weights),
                ghost_weights=str(ghost_weights),
            )
            with path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            recorded = True

        def start_match(
            match_seed: int,
        ) -> None:
            nonlocal session, recorded
            nonlocal simulation_clock
            nonlocal countdown
            nonlocal app_state

            record_match(abort=True)
            recorded = False
            match_config = load(
                profile,
                [*overrides, ("environment.difficulty", selected_difficulty.value),
                 ("environment.match_duration_seconds", selected_duration)],
            ).config
            runner = ghost = None
            if kinds.ghost == "learned":
                ghost = match_policy(ghost_weights, "ghost", match_config, device)
            if kinds.runner == "learned" and selected_mode is not GameMode.SOLO:
                runner = match_policy(runner_weights, "runner", match_config, device)
            gfx.controller_label = (f"Ghost {kinds.ghost}" if selected_mode is GameMode.SOLO
                                    else f"Runner {kinds.runner} • Ghost {kinds.ghost}")
            gfx.mode = selected_mode.value

            session = MatchSession(
                match_config,
                selected_mode,
                seed=match_seed,
                runner=runner,
                ghost=ghost,
            )

            # Difficulty presets use the same graphics
            # settings and world height. Update the
            # renderer's match-specific configuration.
            gfx.config = match_config
            gfx.stats = session.stats
            gfx.reset_effects()

            simulation_clock = FixedStepClock(match_config.game.delta_time)

            gfx.reset_camera(
                session.state,
                session.HUMAN_ID,
            )

            countdown = float(match_config.game.countdown_seconds)

            app_state = (
                AppState.COUNTDOWN if countdown > 0.0 else AppState.HUMAN_PLAYING
            )

        def return_to_menu() -> None:
            nonlocal session
            nonlocal app_state

            if session is not None and not session.is_finished:
                session.abort()

            record_match()
            session = None

            simulation_clock.reset()

            app_state = AppState.MAIN_MENU

        if verify:
            gfx.draw_menu(selected_mode.value, selected_difficulty.value, selected_duration)
            gfx.present()
            start_match(seed)
            gfx.draw_match(session.state, session.HUMAN_ID, countdown=countdown)
            from time import perf_counter
            import json

            samples = []
            for _ in range(config.game.simulation_hz * 2):
                start = perf_counter()
                _, events = session.step(Action.STAY)
                gfx.feedback(session.state, events, session.HUMAN_ID)
                gfx.draw_match(
                    session.state, session.HUMAN_ID, dt=config.game.delta_time
                )
                gfx.present()
                samples.append(1000 * (perf_counter() - start))
                if session.is_finished:
                    break
            ordered = sorted(samples)
            print(
                json.dumps(
                    dict(
                        driver=pygame.display.get_driver(),
                        mode=selected_mode.value,
                        frames=len(samples),
                        frame_ms_mean=sum(samples) / len(samples),
                        frame_ms_p50=ordered[len(samples)//2], frame_ms_p99=ordered[math.ceil(0.99 * len(samples)) - 1],
                        frame_ms_p95=ordered[math.ceil(0.95 * len(samples)) - 1],
                    )
                )
            )
            return 0

        if selected_mode is GameMode.SPECTATOR:
            start_match(next_seed)
            next_seed = (next_seed + 1) % 2**32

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
                    and selected_mode is not GameMode.SPECTATOR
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

                    elif key == pygame.K_TAB:
                        durations = config.game.available_durations
                        index = durations.index(selected_duration) if selected_duration in durations else -1
                        selected_duration = durations[(index + 1) % len(durations)]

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
                        session.abort()
                        app_state = AppState.GAME_OVER
                    elif key == pygame.K_r:
                        start_match(session.seed)
                    elif key == pygame.K_p:
                        resume_state = app_state
                        app_state = AppState.PAUSED

                        simulation_clock.reset()

                elif app_state is AppState.PAUSED:

                    if key == pygame.K_p:
                        simulation_clock.reset()

                        app_state = resume_state

                    elif key == pygame.K_ESCAPE:
                        session.abort()
                        app_state = AppState.GAME_OVER

                    elif key == pygame.K_r:
                        assert session is not None

                        start_match(session.seed)

                elif app_state is AppState.GAME_OVER:

                    if key == pygame.K_q:
                        app_state = AppState.EXIT
                    elif key in (pygame.K_ESCAPE, pygame.K_TAB):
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
                    _, events = session.step(action)
                    gfx.feedback(session.state, events, session.HUMAN_ID)

                    if session.is_finished:
                        simulation_clock.reset()

                        app_state = AppState.GAME_OVER
                        break

            if app_state is AppState.GAME_OVER:
                record_match()

            # No simulation ticks are executed in the
            # menu, countdown, paused or game-over states.

            # ------------------------------------------------
            # 3. Render the current application state.
            # ------------------------------------------------

            if app_state is AppState.MAIN_MENU:
                gfx.draw_menu(
                    selected_mode.value,
                    selected_difficulty.value, selected_duration,
                )

            else:
                assert session is not None

                gfx.draw_match(
                    session.state,
                    session.HUMAN_ID,
                    dt=(
                        min(frame_dt, 0.25)
                        if app_state in (AppState.HUMAN_PLAYING, AppState.GAME_OVER)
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

        record_match(abort=True)

    return 0
