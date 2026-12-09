"""Pygame renderer for Ghost Chase."""

from __future__ import annotations

import math

from dataclasses import dataclass

from src.environment.physics import plan_pursuit
from src.config import Config, DEFAULT_CONFIG

from src.environment import (
    GameState,
    Ghost,
    MovingEntity,
    Runner,
    RunnerOutcome,
    get_effective_speed,
)


@dataclass(slots=True)
class Camera:
    """Horizontal world-to-screen camera."""

    x: float = 0.0

    def reset(
        self,
        target_x: float,
        visible_width: float,
        anchor: float,
    ) -> None:
        self.x = max(
            0.0,
            target_x - visible_width * anchor,
        )

    def update(
        self,
        target_x: float,
        visible_width: float,
        anchor: float,
        smoothing: float,
        dt: float,
    ) -> None:
        desired = max(
            0.0,
            target_x - visible_width * anchor,
        )

        if dt <= 0.0:
            return

        if smoothing <= 0.0:
            self.x = desired
            return

        # Frame-rate-independent camera smoothing.
        alpha = 1.0 - (
            1.0 - smoothing
        ) ** (dt * 60.0)

        self.x += (
            desired - self.x
        ) * alpha


class GraphicsEngine:
    """Read-only visualization of the simulation."""

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
    ) -> None:
        # Import lazily to preserve headless import safety.
        import pygame

        self.pg = pygame
        self.config = config
        self.graphics = config.graphics

        self.width = self.graphics.logical_width
        self.height = self.graphics.logical_height

        if self.width < 640 or self.height < 360:
            raise ValueError(
                "Logical resolution must be at least 640x360."
            )

        self.camera = Camera()

        self._closed = False

        try:
            pygame.display.init()
            pygame.font.init()

            display_info = pygame.display.Info()

            screen_width = (
                display_info.current_w or self.width
            )

            screen_height = (
                display_info.current_h or self.height
            )

            ratio = self.graphics.window_screen_ratio

            window_scale = min(
                screen_width * ratio / self.width,
                screen_height * ratio / self.height,
            )

            window_size = (
                max(1, round(self.width * window_scale)),
                max(1, round(self.height * window_scale)),
            )

            flags = 0

            if self.graphics.fullscreen:
                flags |= pygame.FULLSCREEN

            elif self.graphics.resizable:
                flags |= pygame.RESIZABLE

            pygame.display.set_mode(
                window_size,
                flags,
            )

            pygame.display.set_caption(
                "Ghost Chase | 1337 AI Arcade"
            )

            self.canvas = pygame.Surface(
                (self.width, self.height)
            ).convert()

            self.clock = pygame.time.Clock()

            font_scale = min(
                self.width / 1280,
                self.height / 720,
            )

            self.fonts = {
                name: pygame.font.Font(
                    None,
                    max(12, round(size * font_scale)),
                )
                for name, size in (
                    ("small", 20),
                    ("normal", 26),
                    ("medium", 34),
                    ("large", 48),
                    ("title", 76),
                    ("countdown", 140),
                )
            }

            self.header_height = round(
                self.height * 0.11
            )

            self.footer_height = round(
                self.height * 0.17
            )

            self.play_height = (
                self.height
                - self.header_height
                - self.footer_height
            )

            self.play_rect = pygame.Rect(
                0,
                self.header_height,
                self.width,
                self.play_height,
            )

        except Exception:
            self.close()
            raise

    # ========================================================
    # Lifecycle
    # ========================================================

    def __enter__(self) -> GraphicsEngine:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Release display and font resources."""

        if self._closed:
            return

        self.pg.font.quit()
        self.pg.display.quit()

        self._closed = True

    def tick(self) -> float:
        """Limit rendering FPS and return elapsed real seconds."""

        return self.clock.tick(
            self.graphics.fps
        ) / 1000.0

    def present(self) -> None:
        """Scale the logical canvas into the current window."""

        pg = self.pg

        screen = pg.display.get_surface()

        if screen is None:
            return

        window_width, window_height = screen.get_size()

        scale = min(
            window_width / self.width,
            window_height / self.height,
        )

        target_width = max(
            1,
            round(self.width * scale),
        )

        target_height = max(
            1,
            round(self.height * scale),
        )

        if (target_width, target_height) == (
            self.width,
            self.height,
        ):
            scaled = self.canvas

        else:
            scaled = pg.transform.smoothscale(
                self.canvas,
                (target_width, target_height),
            )

        offset = (
            (window_width - target_width) // 2,
            (window_height - target_height) // 2,
        )

        screen.fill((0, 0, 0))

        screen.blit(scaled, offset)

        pg.display.flip()

    # ========================================================
    # Coordinate conversion
    # ========================================================

    @property
    def world_scale(self) -> float:
        return (
            self.play_height
            / self.config.world.height
        )

    @property
    def visible_world_width(self) -> float:
        return self.width / self.world_scale

    def world_to_screen(
        self,
        x: float,
        y: float,
    ) -> tuple[int, int]:
        """
        Convert world coordinates into coordinates
        local to the gameplay viewport.
        """

        return (
            round(
                (x - self.camera.x)
                * self.world_scale
            ),
            round(y * self.world_scale),
        )

    def reset_camera(
        self,
        state: GameState,
        human_id: str,
    ) -> None:
        runner = state.get_runner(human_id)

        self.camera.reset(
            target_x=runner.x,
            visible_width=self.visible_world_width,
            anchor=self.graphics.camera_lookahead,
        )

    # ========================================================
    # Drawing helpers
    # ========================================================

    def _text(
        self,
        text: str,
        position: tuple[int, int],
        *,
        color=None,
        font: str = "normal",
        anchor: str = "topleft",
        surface=None,
    ) -> None:
        if color is None:
            color = self.graphics.text_color

        if surface is None:
            surface = self.canvas

        image = self.fonts[font].render(
            text,
            True,
            color,
        )

        rect = image.get_rect()

        setattr(rect, anchor, position)

        surface.blit(image, rect)

    @staticmethod
    def _blend(
        first: tuple[int, int, int],
        second: tuple[int, int, int],
        alpha: float,
    ) -> tuple[int, int, int]:
        return tuple(
            round(a + (b - a) * alpha)
            for a, b in zip(first, second)
        )

    def _entity_color(
        self,
        entity: MovingEntity,
        human_id: str,
    ) -> tuple[int, int, int]:
        if isinstance(entity, Ghost):
            return self.graphics.ghost_color

        if entity.entity_id == human_id:
            return self.graphics.human_color

        return self.graphics.runner_color

    def _entity_label(
        self,
        entity: MovingEntity,
        human_id: str,
    ) -> str:
        if isinstance(entity, Ghost):
            return "GHOST"

        if getattr(self, "mode", "") == "spectator":
            return f"AI RUNNER {entity.entity_id[-1]}"
        if entity.entity_id == human_id:
            return "YOU"

        return "CPU RUNNER"

    # ========================================================
    # World rendering
    # ========================================================

    def _draw_background(self, surface) -> None:
        pg = self.pg

        surface.fill(
            self.graphics.background_color
        )

        grid_size = max(
            12,
            round(64.0 * self.world_scale),
        )

        offset = (
            -round(
                self.camera.x * self.world_scale
            )
        ) % grid_size

        for x in range(offset, self.width, grid_size):
            pg.draw.line(
                surface,
                self.graphics.grid_color,
                (x, 0),
                (x, self.play_height),
            )

        for y in range(0, self.play_height, grid_size):
            pg.draw.line(
                surface,
                self.graphics.grid_color,
                (0, y),
                (self.width, y),
            )

        # Highlight the upper and lower world boundaries.
        pg.draw.line(
            surface,
            self.graphics.obstacle_color,
            (0, 0),
            (self.width, 0),
            2,
        )

        pg.draw.line(
            surface,
            self.graphics.obstacle_color,
            (0, self.play_height - 1),
            (self.width, self.play_height - 1),
            2,
        )

    def _draw_obstacles(
        self,
        surface,
        state: GameState,
    ) -> None:
        pg = self.pg
        scale = self.world_scale

        for obstacle in state.obstacles:
            x, y = self.world_to_screen(
                obstacle.x,
                obstacle.y,
            )

            width = max(
                1,
                round(obstacle.width * scale),
            )

            height = max(
                1,
                round(obstacle.height * scale),
            )

            if x + width < 0 or x > self.width:
                continue

            rect = pg.Rect(
                x,
                y,
                width,
                height,
            )

            pg.draw.rect(
                surface,
                self.graphics.obstacle_color,
                rect,
                border_radius=3,
            )

            pg.draw.rect(
                surface,
                self.graphics.secondary_text_color,
                rect,
                width=1,
                border_radius=3,
            )

            if width > 8 and height > 12:
                pg.draw.line(
                    surface,
                    self.graphics.secondary_text_color,
                    (x + 4, y + 5),
                    (x + 4, y + height - 5),
                    2,
                )

    def _draw_apples(
        self,
        surface,
        state: GameState,
    ) -> None:
        pg = self.pg

        for apple in state.active_apples:
            x, y = self.world_to_screen(
                apple.x,
                apple.y,
            )

            radius = max(
                3,
                round(
                    apple.radius * self.world_scale
                ),
            )

            if x + radius < 0 or x - radius > self.width:
                continue

            color = self.graphics.apple_color

            glow = self._blend(
                self.graphics.background_color,
                color,
                0.15,
            )

            pg.draw.circle(
                surface,
                glow,
                (x, y),
                radius + 5,
            )

            lobe = max(
                2,
                round(radius * 0.70),
            )

            pg.draw.circle(
                surface,
                color,
                (x - radius // 3, y),
                lobe,
            )

            pg.draw.circle(
                surface,
                color,
                (x + radius // 3, y),
                lobe,
            )

            pg.draw.line(
                surface,
                self.graphics.success_color,
                (x, y - radius // 2),
                (x + 3, y - radius - 2),
                2,
            )

    def _draw_offscreen_indicator(
        self,
        surface,
        entity: MovingEntity,
        x: int,
        y: int,
        human_id: str,
    ) -> None:
        pg = self.pg

        color = self._entity_color(
            entity,
            human_id,
        )

        label = self._entity_label(
            entity,
            human_id,
        )

        y = max(
            20,
            min(self.play_height - 20, y),
        )

        if x < 0:
            points = [
                (5, y),
                (17, y - 8),
                (17, y + 8),
            ]

            text_position = (23, y)
            anchor = "midleft"

        else:
            points = [
                (self.width - 5, y),
                (self.width - 17, y - 8),
                (self.width - 17, y + 8),
            ]

            text_position = (self.width - 23, y)
            anchor = "midright"

        pg.draw.polygon(
            surface,
            color,
            points,
        )

        self._text(
            label,
            text_position,
            color=color,
            font="small",
            anchor=anchor,
            surface=surface,
        )

    def _draw_entity(
        self,
        surface,
        entity: MovingEntity,
        state: GameState,
        human_id: str,
    ) -> None:
        pg = self.pg

        color = self._entity_color(
            entity,
            human_id,
        )

        x, y = self.world_to_screen(
            entity.x,
            entity.y,
        )

        radius = max(
            5,
            round(
                entity.radius * self.world_scale
            ),
        )

        if x + radius < 0 or x - radius > self.width:
            self._draw_offscreen_indicator(
                surface,
                entity,
                x,
                y,
                human_id,
            )

            return

        alive = (
            not isinstance(entity, Runner)
            or entity.alive
        )

        if not alive:
            color = self.graphics.danger_color

        if alive:
            # Velocity-based visual trail. This is not
            # part of the simulation state.
            for index in range(4, 0, -1):
                offset = entity.velocity * (
                    index * 0.035
                )

                trail_x, trail_y = (
                    self.world_to_screen(
                        entity.x - offset.x,
                        entity.y - offset.y,
                    )
                )

                trail_color = self._blend(
                    self.graphics.background_color,
                    color,
                    0.4 / index,
                )

                pg.draw.circle(
                    surface,
                    trail_color,
                    (trail_x, trail_y),
                    max(2, radius - index * 2),
                )

        glow_color = self._blend(
            self.graphics.background_color,
            color,
            0.18,
        )

        pg.draw.circle(
            surface,
            glow_color,
            (x, y),
            radius + 6,
        )

        if isinstance(entity, Ghost):
            self._draw_ghost_shape(
                surface,
                x,
                y,
                radius,
                color,
            )

        else:
            pg.draw.circle(
                surface,
                color,
                (x, y),
                radius,
            )

            pg.draw.circle(
                surface,
                self.graphics.text_color,
                (
                    x + radius // 3,
                    y - radius // 4,
                ),
                max(2, radius // 4),
            )

        if entity.has_active_boost(state.tick):
            pg.draw.circle(
                surface,
                self.graphics.apple_color,
                (x, y),
                radius + 3,
                width=2,
            )

        if (
            isinstance(entity, Runner)
            and entity.has_active_penalty(state.tick)
        ):
            pg.draw.circle(
                surface,
                self.graphics.danger_color,
                (x, y),
                radius + 6,
                width=2,
            )

        label_y = y - radius - 7

        if label_y < 15:
            label_y = y + radius + 19

        self._text(
            self._entity_label(entity, human_id),
            (
                max(55, min(self.width - 55, x)),
                label_y,
            ),
            color=color,
            font="small",
            anchor="midbottom",
            surface=surface,
        )

    def _draw_ghost_shape(
        self,
        surface,
        x: int,
        y: int,
        radius: int,
        color: tuple[int, int, int],
    ) -> None:
        pg = self.pg

        # Rounded head.
        pg.draw.circle(
            surface,
            color,
            (x, y - radius // 4),
            radius,
        )

        # Ghost body with a zigzag lower edge.
        points = [
            (x - radius, y - radius // 4),
            (x + radius, y - radius // 4),
            (x + radius, y + radius),
            (x + radius // 2, y + radius // 2),
            (x, y + radius),
            (x - radius // 2, y + radius // 2),
            (x - radius, y + radius),
        ]

        pg.draw.polygon(
            surface,
            color,
            points,
        )

        eye_width = max(3, radius // 3)
        eye_height = max(5, radius // 2)

        for eye_x in (
            x - radius // 3,
            x + radius // 3,
        ):
            pg.draw.ellipse(
                surface,
                self.graphics.background_color,
                pg.Rect(
                    eye_x - eye_width // 2,
                    y - eye_height // 2,
                    eye_width,
                    eye_height,
                ),
            )

    # ========================================================
    # HUD
    # ========================================================

    def _draw_header(
        self,
        state: GameState,
    ) -> None:
        self._text(
            "1337 AI ARCADE",
            (18, 10),
            font="small",
            color=self.graphics.ghost_color,
        )

        self._text(
            getattr(self, "mode", "Ghost Chase").upper() + (" • SCRIPTED" if getattr(self,"scripted",False) else ""),
            (18, self.header_height - 10),
            font="medium",
            anchor="bottomleft",
        )

        remaining = state.remaining_seconds(
            self.config.game.match_duration_ticks
        )

        seconds = math.ceil(remaining)

        timer = (
            f"{seconds // 60:02d}:"
            f"{seconds % 60:02d}"
        )

        self._text(
            timer,
            (
                self.width // 2,
                self.header_height // 2,
            ),
            font="large",
            anchor="center",
            color=(
                self.graphics.danger_color
                if remaining <= 10.0
                else self.graphics.text_color
            ),
        )

        self._text(
            self.config.difficulty.value.upper(),
            (
                self.width - 18,
                self.header_height // 2,
            ),
            color=self.graphics.apple_color,
            font="medium",
            anchor="midright",
        )

        if self.graphics.show_fps:
            self._text(
                f"{self.clock.get_fps():.0f} FPS",
                (self.width - 18, 8),
                color=self.graphics.secondary_text_color,
                font="small",
                anchor="topright",
            )

    def _entity_status(
        self,
        entity: MovingEntity,
        tick: int,
        pursuit_mode: str = "",
    ) -> str:
        if isinstance(entity, Runner) and not entity.alive:
            return "CAPTURED"

        boosted = entity.has_active_boost(tick)

        slowed = (
            isinstance(entity, Runner)
            and entity.has_active_penalty(tick)
        )

        if isinstance(entity, Ghost) and pursuit_mode:
            return pursuit_mode + (" + BOOST" if boosted else "")

        if boosted and slowed:
            return "BOOSTED + SLOWED"

        if boosted:
            return "BOOSTED"

        if slowed:
            return "SLOWED"

        return "PURSUING" if isinstance(entity, Ghost) else "NORMAL"

    def _draw_footer(
        self,
        state: GameState,
        human_id: str,
    ) -> None:
        pg = self.pg

        entities = [
            state.get_runner(human_id),
            *(
                runner
                for runner in state.runners
                if runner.entity_id != human_id
            ),
        ]

        if state.ghost is not None:
            entities.append(state.ghost)

        top = (
            self.header_height
            + self.play_height
        )

        gap = 12
        padding = 16

        card_width = (
            self.width
            - padding * 2
            - gap * (len(entities) - 1)
        ) // len(entities)

        card_height = round(
            self.footer_height * 0.70
        )

        for index, entity in enumerate(entities):
            left = (
                padding
                + index * (card_width + gap)
            )

            color = self._entity_color(
                entity,
                human_id,
            )

            rect = pg.Rect(
                left,
                top + 8,
                card_width,
                card_height,
            )

            pg.draw.rect(
                self.canvas,
                self.graphics.surface_color,
                rect,
                border_radius=6,
            )

            speed = get_effective_speed(
                entity,
                state.tick,
                self.config.physics,
            )

            status = self._entity_status(
                entity,
                state.tick,
                plan_pursuit(entity, state.active_runners, state.tick, self.config).mode
                if isinstance(entity, Ghost) and not state.is_finished else "",
            )

            self._text(
                self._entity_label(entity, human_id),
                (left + 10, rect.top + 5),
                color=color,
                font="small",
            )

            self._text(
                f"{speed:+.0f} u/s",
                (left + 10, rect.centery + 7),
                color=color,
                font="medium",
                anchor="midleft",
            )

            self._text(
                status,
                (rect.right - 10, rect.centery + 7),
                font="small",
                color=self.graphics.secondary_text_color,
                anchor="midright",
            )

        self._text(
            "W / S or UP / DOWN: Move    |    "
            "P: Pause    |    R: Restart    |    ESC: End match",
            (self.width // 2, self.height - 8),
            font="small",
            color=self.graphics.secondary_text_color,
            anchor="midbottom",
        )

    # ========================================================
    # Menus and overlays
    # ========================================================

    def draw_menu(
        self,
        selected_mode: str,
        difficulty: str,
    ) -> None:
        pg = self.pg

        self.canvas.fill(
            self.graphics.background_color
        )

        center_x = self.width // 2

        self._text(
            "1337 AI ARCADE",
            (center_x, round(self.height * 0.10)),
            color=self.graphics.ghost_color,
            font="normal",
            anchor="center",
        )

        self._text(
            "GHOST CHASE",
            (center_x, round(self.height * 0.21)),
            font="title",
            anchor="center",
        )

        self._text(
            "Escape the ghost. Outlast the other runner.",
            (center_x, round(self.height * 0.30)),
            color=self.graphics.secondary_text_color,
            font="normal",
            anchor="center",
        )

        options = (
            (
                "competitive",
                "COMPETITIVE CHASE",
                "Outlast the other runner",
            ),
            (
                "solo",
                "SOLO SURVIVAL",
                "Survive alone against the ghost",
            ),
            ("spectator", "AI SPECTATOR", "Watch both runners and the ghost"),
        )

        card_width = round(self.width * 0.52)
        card_height = round(self.height * 0.11)

        for index, (mode, title, subtitle) in enumerate(options):
            y = round(
                self.height * (0.345 + index * 0.122)
            )

            rect = pg.Rect(
                center_x - card_width // 2,
                y,
                card_width,
                card_height,
            )

            selected = mode == selected_mode

            pg.draw.rect(
                self.canvas,
                self.graphics.surface_color,
                rect,
                border_radius=8,
            )

            if selected:
                pg.draw.rect(
                    self.canvas,
                    self.graphics.human_color,
                    rect,
                    width=2,
                    border_radius=8,
                )

            self._text(
                title,
                (
                    center_x,
                    rect.top + rect.height // 3,
                ),
                font="medium",
                color=(
                    self.graphics.human_color
                    if selected
                    else self.graphics.text_color
                ),
                anchor="center",
            )

            self._text(
                subtitle,
                (
                    center_x,
                    rect.top + rect.height * 3 // 4,
                ),
                font="small",
                color=self.graphics.secondary_text_color,
                anchor="center",
            )

        self._text(
            f"<  {difficulty.upper()}  >",
            (center_x, round(self.height * 0.74)),
            font="medium",
            color=self.graphics.apple_color,
            anchor="center",
        )

        self._text(
            "UP / DOWN: Mode    |    LEFT / RIGHT: Difficulty",
            (center_x, round(self.height * 0.83)),
            color=self.graphics.secondary_text_color,
            font="normal",
            anchor="center",
        )

        self._text(
            "ENTER: Play    |    ESC: Quit",
            (center_x, round(self.height * 0.89)),
            font="normal",
            anchor="center",
        )

        self._text(
            "SCRIPTED DEMO" if getattr(self, "scripted", False) else "FROZEN DQN POLICIES",
            (center_x, self.height - 12),
            color=self.graphics.secondary_text_color,
            font="small",
            anchor="midbottom",
        )

    def _draw_overlay(
        self,
        title: str,
        subtitle: str,
        color: tuple[int, int, int],
        *,
        countdown: bool = False,
    ) -> None:
        pg = self.pg

        shade = pg.Surface(
            (self.width, self.play_height),
            pg.SRCALPHA,
        )

        shade.fill((0, 0, 0, 175))

        self.canvas.blit(
            shade,
            (0, self.header_height),
        )

        center_y = (
            self.header_height
            + self.play_height // 2
        )

        self._text(
            title,
            (
                self.width // 2,
                center_y - 28,
            ),
            color=color,
            font="countdown" if countdown else "title",
            anchor="center",
        )

        self._text(
            subtitle,
            (
                self.width // 2,
                center_y + 48,
            ),
            font="normal",
            anchor="center",
        )

    # ========================================================
    # Public rendering interface
    # ========================================================

    def draw_match(
        self,
        state: GameState,
        human_id: str,
        *,
        dt: float = 0.0,
        countdown: float | None = None,
        paused: bool = False,
    ) -> None:
        """Render one immutable game state."""

        human = state.get_runner(human_id)

        self.camera.update(
            target_x=human.x,
            visible_width=self.visible_world_width,
            anchor=self.graphics.camera_lookahead,
            smoothing=self.graphics.camera_smoothing,
            dt=dt,
        )

        self.canvas.fill(
            self.graphics.background_color
        )

        viewport = self.canvas.subsurface(
            self.play_rect
        )

        self._draw_background(viewport)
        self._draw_obstacles(viewport, state)
        self._draw_apples(viewport, state)

        if state.ghost is not None:
            self._draw_entity(
                viewport,
                state.ghost,
                state,
                human_id,
            )

        for runner in state.runners:
            if runner.entity_id != human_id:
                self._draw_entity(
                    viewport,
                    runner,
                    state,
                    human_id,
                )

        # Draw the human last so the participant can
        # distinguish their character when runners overlap.
        self._draw_entity(
            viewport,
            human,
            state,
            human_id,
        )

        self._draw_header(state)
        self._draw_footer(state, human_id)

        if countdown is not None:
            self._draw_overlay(
                str(max(1, math.ceil(countdown))),
                "Get ready to run",
                self.graphics.human_color,
                countdown=True,
            )

        elif paused:
            self._draw_overlay(
                "PAUSED",
                "P: Resume    |    R: Restart    |    ESC: Menu",
                self.graphics.text_color,
            )

        elif state.result is not None:
            outcome = state.result.outcome_for_runner(
                human_id
            )

            title, color = {
                RunnerOutcome.WIN: (
                    "WIN",
                    self.graphics.success_color,
                ),
                RunnerOutcome.LOSS: (
                    "LOSS",
                    self.graphics.danger_color,
                ),
                RunnerOutcome.DRAW: (
                    "DRAW",
                    self.graphics.apple_color,
                ),
                RunnerOutcome.ABORTED: (
                    "MATCH ABORTED",
                    self.graphics.secondary_text_color,
                ),
            }[outcome]

            elapsed = state.result.elapsed_seconds

            captured = state.result.captured_runner_ids
            reason = {"capture": "Ghost caught " + " and ".join(
                self._entity_label(state.get_runner(i), human_id) for i in captured),
                "timeout": "Time limit reached", "aborted": "Match ended by player"}[state.result.reason.value]
            if getattr(self, "mode", "") == "spectator":
                title = f"AI RUNNER 0 • {outcome.value.upper()}"
            self._draw_overlay(
                title,
                f"{reason} ({elapsed:.1f}s)"
                "    |    R / ENTER: Replay    |    ESC: Menu",
                color,
            )
