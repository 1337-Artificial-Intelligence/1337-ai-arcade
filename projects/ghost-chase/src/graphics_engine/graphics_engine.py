"""Pygame renderer for Ghost Chase."""

from __future__ import annotations

import math

from dataclasses import dataclass

from src.environment.physics import plan_pursuit
from src.config import CHALLENGE_NAMES, Config, DEFAULT_CONFIG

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

            self.stats = {}
            self.reset_effects()
            self.vignette = pygame.Surface(self.play_rect.size, pygame.SRCALPHA)
            for i in range(24):
                pygame.draw.rect(self.vignette, (201, 29, 52, 140 - 5*i),
                                 self.vignette.get_rect().inflate(-2*i, -2*i), 1)
            self.sounds = {}
            if config.effects.sound:
                # Short arcade tones synthesized once using the standard library.
                from array import array
                try:
                    pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=256)
                    rate, _, channels = pygame.mixer.get_init()
                    for name, hz, length, slide in (("apple", 500, .1, 1700), ("hit", 110, .1, -180),
                                                    ("open", 330, .30, 850), ("escape", 460, .25, 1200)):
                        wave = array("h")
                        for i in range(int(rate*length)):
                            t = i / rate
                            sample = round(3000 * (1 - t/length) * math.sin(math.tau*(hz*t+slide*t*t/2)))
                            wave.extend([sample]*channels)
                        self.sounds[name] = pygame.mixer.Sound(buffer=wave)
                except pygame.error:
                    pass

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

        if self.pg.mixer.get_init():
            self.pg.mixer.quit()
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

    def reset_effects(self):
        self.effect_clock = 0.0
        self.bursts = []
        self.shake_until = 0.0
        self.opened_at = None

    def feedback(self, state, events, human_id):
        def tone(key):
            if self.config.effects.sound and key in self.sounds:
                self.sounds[key].play()
        if state.door and state.tick == state.door.unlock_tick and state.instant_tick == state.tick:
            self.opened_at = self.effect_clock
            tone("open")
        for kind, contacts in (("apple", events.collected_apples), ("hit", events.obstacle_collisions),
                               ("escape", events.escapes)):
            for event in contacts:
                entity = state.ghost if event.entity_id == "ghost_0" else state.get_runner(event.entity_id)
                if self.config.effects.particles or kind == "escape":
                    self.bursts.append((self.effect_clock, kind, entity.x, entity.y))
                if kind == "hit" and entity.entity_id == human_id and self.config.effects.screen_shake:
                    self.shake_until = self.effect_clock + .13
                tone(kind)

    def _draw_bursts(self, viewport):
        self.bursts = [b for b in self.bursts if self.effect_clock - b[0] < .45]
        for born, kind, wx, wy in self.bursts:
            t = (self.effect_clock - born) / .45
            x, y = self.world_to_screen(wx, wy)
            color = {"apple": self.graphics.apple_color, "hit": self.graphics.danger_color,
                     "escape": (109, 255, 174)}[kind]
            if kind == "escape":
                self.pg.draw.circle(viewport, color, (x+round(12*t), y), max(1, round(14*(1-t))), 2)
            if self.config.effects.particles:
                for i in range(8):
                    a = i * math.tau / 8
                    self.pg.draw.circle(viewport, color, (x+round(28*t*math.cos(a)), y+round(28*t*math.sin(a))),
                                        max(1, round(3*(1-t))))

    def _draw_exit(self, viewport, state):
        door = state.door
        if door is None:
            return
        pg = self.pg
        x, y = self.world_to_screen(door.x, door.y)
        w, h = max(16, round(door.width*self.world_scale)), round(door.height*self.world_scale)
        if x > self.width + w or x < -2*w:
            return
        rect = pg.Rect(x, y-h//2, w, h)
        opened = door.unlocked(state.instant_tick)
        light = (111, 255, 172) if opened else (66, 153, 112)
        for start, end in ((0, rect.top), (rect.bottom, self.play_height)):
            pg.draw.line(viewport, (51, 103, 82), (x, start), (x, end), 3)
            for yy in range(start+6, end, 18):
                pg.draw.line(viewport, (63, 135, 100), (x, yy), (x+6, yy-5), 2)
        pg.draw.rect(viewport, (23, 60, 48), rect.inflate(12, 12), border_radius=9)
        pg.draw.rect(viewport, (10, 32, 28), rect, border_radius=5)
        pg.draw.rect(viewport, light, rect, 3, border_radius=5)
        opening = min(1.0, max(0.0, (state.instant_tick-door.unlock_tick)/state.simulation_hz/.35))
        if opened and self.opened_at is not None:
            opening = max(opening, min(1, (self.effect_clock-self.opened_at)/.35))
        panel = round((w-6)*(1-opening)/2)
        if panel:
            for left in (rect.left+3, rect.right-3-panel):
                pg.draw.rect(viewport, (38, 89, 66), (left, rect.top+4, panel, h-8))
        if not opened:
            pg.draw.circle(viewport, light, (rect.centerx,y-4), 5, 2)
            pg.draw.rect(viewport, light, (rect.centerx-7,y-3,14,10), border_radius=2)
        elif self.config.effects.particles:
            for i in range(7):
                phase = (state.elapsed_seconds*.6+i/7)%1
                pg.draw.circle(viewport, light, (x+5+int((w-10)*((i*.37)%1)),rect.bottom-4-int((h-8)*phase)), 2)
        self._text("EXIT", (rect.centerx, rect.top-8), color=light, font="small", anchor="midbottom", surface=viewport)

    def _draw_progress(self, state, human_id):
        game = self.config.game
        # Two scales: the clock is temporal; markers use shared physical coordinates.
        y = self.header_height - 11
        left, right = self.width*0.66, self.width*0.85
        pg = self.pg
        pg.draw.line(self.canvas, (62, 71, 78), (left,y), (right,y), 2)
        entities = [*state.runners, *([state.ghost] if state.ghost else [])]
        lo = state.door.progress_origin if state.door else min(e.x for e in entities)
        hi = state.door.x if state.door else max(e.x for e in entities)
        for e in entities:
            x = left+(right-left)*min(1,max(0,(e.x-lo)/max(1,hi-lo)))
            pg.draw.circle(self.canvas, self._entity_color(e, human_id), (round(x),y), 4)
        if state.door:
            pg.draw.line(self.canvas, (103,248,152), (right,y-6),(right,y+6),2)
        else:
            fraction = min(1, state.tick/game.match_duration_ticks)
            pg.draw.line(self.canvas, (97,135,140), (left,y+6),(left+(right-left)*fraction,y+6),2)
        self._text("FIELD TO EXIT" if state.door else "FIELD  /  CLOCK", (left,y-8),
                   font="small", anchor="bottomleft", color=self.graphics.secondary_text_color)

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

        if isinstance(entity, Runner) and entity.escaped:
            return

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

        if alive and self.config.effects.speed_trails:
            # Velocity-based visual trail. This is not
            # part of the simulation state.
            count = 6 if entity.has_active_boost(state.tick) else 4
            if isinstance(entity, Runner) and entity.has_active_penalty(state.tick):
                count = 2
            for index in range(count, 0, -1):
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

        open_gate = bool(state.door and state.door.unlocked(state.instant_tick))
        if open_gate:
            remaining = max(0, state.door.deadline_tick-state.instant_tick)/state.simulation_hz
        phase = "ESCAPE WINDOW" if open_gate else ("FINAL STRETCH" if state.door else "PURSUIT")
        self._text(phase, (self.width//2, self.header_height-5), anchor="midbottom", font="small",
                   color=(108, 230, 161) if state.door else self.graphics.secondary_text_color)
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
        if isinstance(entity, Runner) and entity.escaped:
            return "ESCAPED"
        if isinstance(entity, Runner) and not entity.alive:
            return "CAPTURED"

        boosted = entity.has_active_boost(tick)

        slowed = (
            isinstance(entity, Runner)
            and entity.has_active_penalty(tick)
        )

        if isinstance(entity, Ghost) and pursuit_mode:
            return pursuit_mode + (" + BOOST" if boosted else "")

        if boosted or slowed:
            effects = []
            for label, mod in (("BOOST",entity.boost), ("SLOW",getattr(entity, "penalty",None))):
                if mod and mod.is_active(tick):
                    effects.append(f"{label} {mod.remaining_ticks(tick)/self.config.game.simulation_hz:.1f}s")
            return "  ".join(effects)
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
                plan_pursuit(entity, state.active_runners, state.tick, self.config, state.door).mode
                if isinstance(entity, Ghost) and not state.is_finished else "",
            )

            self._text(
                self._entity_label(entity, human_id) + (
                    f"   {self.stats[entity.entity_id]['apples']} apples   {self.stats[entity.entity_id]['obstacles']} hits"
                    if entity.entity_id in self.stats else ""),
                (left + 10, rect.top + 5),
                color=color,
                font="small",
            )

            self._text(
                f"{(entity.velocity.x if state.door else speed):+.0f} u/s",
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
        duration: int | None = None,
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
            "Reach the green exit when the clock runs out.",
            (center_x, round(self.height * 0.30)),
            color=self.graphics.secondary_text_color,
            font="normal",
            anchor="center",
        )

        options = (
            (
                "competitive",
                "HUMAN VS AI",
                "Escape or let the ghost catch your rival first",
            ),
            (
                "solo",
                "SOLO ESCAPE",
                "One runner, one ghost, one exit",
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

        seconds = duration or self.config.game.match_duration_seconds
        length = f"{seconds//60} min" if seconds % 60 == 0 else f"{seconds}s"
        self._text(
            f"<  {difficulty.upper()}  >     {CHALLENGE_NAMES.get(seconds,'Custom Escape')}  •  Gate unlocks after {length}",
            (center_x, round(self.height * 0.74)),
            font="medium",
            color=self.graphics.apple_color,
            anchor="center",
        )

        self._text(
            "UP / DOWN: Mode    |    LEFT / RIGHT: Difficulty    |    TAB: Duration",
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

        focus = human
        if getattr(self, "mode", "") == "spectator" and human.escaped and state.active_runners:
            focus = state.active_runners[0]
        self.camera.update(
            target_x=focus.x,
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

        self.effect_clock += dt
        original_camera = self.camera.x
        if self.shake_until > self.effect_clock:
            self.camera.x += 2 * math.sin(110*self.effect_clock)
        self._draw_background(viewport)
        if state.door:
            viewport.fill((3, 10, 5), special_flags=self.pg.BLEND_RGB_ADD)
        self._draw_exit(viewport, state)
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

        self._draw_bursts(viewport)
        self.camera.x = original_camera
        if state.ghost:
            distance = human.position.distance_to(state.ghost.position)
            intensity = max(0, 1-distance/self.config.effects.warning_distance)
            if self.config.effects.proximity_warning and intensity and not human.escaped:
                self.vignette.set_alpha(round(255*intensity))
                viewport.blit(self.vignette, (0,0))
            self._text(f"GHOST  {distance:.0f} u", (12, 8), font="small", surface=viewport)
        if state.door and self.config.effects.final_countdown:
            opened = state.door.unlocked(state.instant_tick)
            msg = ("EXIT OPEN  •  ALIGN WITH THE GATE" if opened else
                   f"FINAL STRETCH    EXIT AHEAD  ›    OPENS IN {math.ceil(state.remaining_seconds(self.config.game.match_duration_ticks))}s")
            self._text(msg, (self.width//2, 12), color=(133,255,180), font="normal", anchor="midtop", surface=viewport)
        self._draw_header(state)
        self._draw_progress(state, human_id)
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

        elif state.result is not None or (human.escaped and getattr(self,"mode","") != "spectator"):
            if any(b[1] == "escape" for b in self.bursts):
                return  # Presentation only; authoritative play has already stopped.
            reason = state.reason_for(human_id)
            title, description = {
                "escaped": ("ESCAPED", "You reached the escape door."),
                "timeout": ("VICTORY", "You survived the challenge."),
                "capture": ("CAPTURED", "The ghost caught you."),
                "opponent_capture": ("VICTORY", "The ghost caught your competitor."),
                "simultaneous_capture": ("DRAW", "Both runners were captured simultaneously."),
                "escape_expired": ("ESCAPE FAILED", "You missed the exit before the escape window closed."),
                "aborted": ("MATCH ABORTED", "You ended the match."),
            }[reason]
            result = state.result.outcome_for_runner(human_id).value if state.result else "win"
            if getattr(self,"mode","") == "spectator":
                description = f"AI runner 0  •  {reason.replace('_',' ')}"
            color = self.graphics.success_color if result == "win" else (
                self.graphics.danger_color if result == "loss" else self.graphics.apple_color)
            self._draw_overlay(title, description, color)
            cy = self.header_height + self.play_height//2
            survived = human.escaped_at/state.simulation_hz if human.escaped else state.result.elapsed_seconds
            detail = f"{result.upper()}    •    {self.config.game.match_duration_seconds}s challenge    •    {survived:.2f}s survived"
            if state.door and state.door.unlocked(state.instant_tick):
                detail += f"    •    {max(0,survived-self.config.game.match_duration_seconds):.2f}s in escape"
            self._text(detail, (self.width//2,cy+80), font="small", anchor="center")
            if human_id in self.stats:
                stats = self.stats[human_id]
                self._text(f"{stats['apples']} apples    •    {stats['obstacles']} obstacles    •    Closest ghost {stats['closest_ghost']:.1f} u",
                           (self.width//2,cy+106), font="small", anchor="center")
            self._text("ENTER  Play again     TAB  Change settings     ESC  Menu     Q  Exit",
                       (self.width//2,cy+140), font="normal", anchor="center")
