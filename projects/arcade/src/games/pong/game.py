"""Pong scene: difficulty select, match, pause menu, game over."""
from __future__ import annotations

import pygame

from src import config as C
from src.core.scene_manager import Scene, SceneManager
from src.games.pong.ai_opponent import DIFFICULTIES, PongAI
from src.games.pong.entities import PongWorld
from src.ui.widgets import (Button, MenuItem, VerticalMenu, draw_background, draw_panel,
                            draw_text)

ARENA = pygame.Rect(C.PONG_ARENA_POS, C.PONG_ARENA)


class PongScene(Scene):
    def __init__(self, manager: SceneManager) -> None:
        super().__init__(manager)
        self.world = PongWorld()
        self.difficulty_key = "normal"
        self.ai = PongAI(DIFFICULTIES[self.difficulty_key])
        self.state = "ready"  # ready | playing | paused | over
        self.show_debug = False
        self._time = 0.0
        cx = C.WINDOW_SIZE[0] // 2
        self.diff_buttons = [
            Button((cx - 330 + i * 225, 330, 210, 56), DIFFICULTIES[k].name,
                   (lambda key=k: self.set_difficulty(key)), accent=C.MAGENTA, size=24)
            for i, k in enumerate(DIFFICULTIES)
        ]
        self.pause_menu = VerticalMenu([
            MenuItem("Resume", self._resume, accent=C.GREEN),
            MenuItem("Restart match", self._restart, accent=C.YELLOW),
            MenuItem("Main menu", self._menu, accent=C.RED),
        ], cx, 250, width=420, item_height=62, gap=14, label_size=26)

    # ----------------------------------------------------------------- actions
    def set_difficulty(self, key: str) -> None:
        self.difficulty_key = key
        self.ai = PongAI(DIFFICULTIES[key])

    def _start(self) -> None:
        self.world.reset_match()
        self.ai = PongAI(DIFFICULTIES[self.difficulty_key])
        self.state = "playing"

    _restart = _start

    def _resume(self) -> None:
        self.state = "playing"

    def _menu(self) -> None:
        self.manager.switch("menu")

    def _sfx(self, name: str) -> None:
        if self.manager.sfx:
            self.manager.sfx.play(name)

    # ------------------------------------------------------------------ events
    def handle_event(self, event: pygame.event.Event) -> None:
        if self.state == "paused":
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self._resume()
            else:
                self.pause_menu.handle_event(event)
            return
        if self.state == "ready":
            for button in self.diff_buttons:
                button.handle_event(event)
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        if key == pygame.K_ESCAPE:
            if self.state == "playing":
                self.state = "paused"
                self.pause_menu.selected = 0
            else:
                self._menu()
        elif key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
            if self.state in ("ready", "over"):
                self._start()
        elif key == pygame.K_t:
            self.show_debug = not self.show_debug
        elif self.state == "ready":
            keys = {pygame.K_1: "easy", pygame.K_2: "normal", pygame.K_3: "hard"}
            names = list(DIFFICULTIES)
            idx = names.index(self.difficulty_key)
            if key in keys:
                self.set_difficulty(keys[key])
            elif key == pygame.K_LEFT:
                self.set_difficulty(names[max(0, idx - 1)])
            elif key == pygame.K_RIGHT:
                self.set_difficulty(names[min(len(names) - 1, idx + 1)])

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        self._time += dt
        if self.state != "playing":
            return
        pressed = pygame.key.get_pressed()
        direction = ((pressed[pygame.K_s] or pressed[pygame.K_DOWN])
                     - (pressed[pygame.K_w] or pressed[pygame.K_UP]))
        ai_velocity = self.ai.update(dt, self.world)
        events = self.world.update(dt, direction * C.PONG_PLAYER_SPEED, ai_velocity)
        for event in events:
            if event in ("paddle", "wall"):
                self._sfx(event)
            elif event.startswith("score"):
                self._sfx("score")
            elif event == "win":
                self._sfx("win")
        if self.world.winner:
            self.state = "over"

    # -------------------------------------------------------------------- draw
    def draw(self, surface: pygame.Surface) -> None:
        draw_background(surface, self._time)
        cx = C.WINDOW_SIZE[0] // 2
        draw_text(surface, "AI PONG", 34, C.MAGENTA, (40, 28), bold=True)
        draw_text(surface, f"Difficulty: {DIFFICULTIES[self.difficulty_key].name}", 20,
                  C.MUTED, (40, 78))
        draw_text(surface, str(self.world.score_left), 80, C.CYAN, (cx - 90, 70), "center", bold=True)
        draw_text(surface, str(self.world.score_right), 80, C.MAGENTA, (cx + 90, 70), "center", bold=True)
        draw_text(surface, f"First to {self.world.win_score}", 18, C.MUTED, (cx, 118), "center")
        draw_text(surface, "W/S or Up/Down: move   Esc: pause   T: AI target", 18, C.MUTED,
                  (1240, 40), "topright")

        pygame.draw.rect(surface, (14, 17, 34), ARENA)
        pygame.draw.rect(surface, C.MUTED, ARENA, 2)
        for y in range(ARENA.top + 10, ARENA.bottom, 34):
            pygame.draw.line(surface, C.GRID, (ARENA.centerx, y), (ARENA.centerx, y + 16), 4)
        w = self.world
        for paddle, color in ((w.left, C.CYAN), (w.right, C.MAGENTA)):
            rect = pygame.Rect(0, 0, int(paddle.width), int(paddle.height))
            rect.center = (ARENA.x + int(paddle.x), ARENA.y + int(paddle.y))
            pygame.draw.rect(surface, color, rect, border_radius=6)
        if self.show_debug and self.ai.target_y is not None:
            ty = ARENA.y + int(self.ai.target_y)
            pygame.draw.line(surface, C.YELLOW, (ARENA.right - 90, ty), (ARENA.right - 10, ty), 3)
        pygame.draw.circle(surface, C.TEXT, (ARENA.x + int(w.ball.x), ARENA.y + int(w.ball.y)),
                           int(w.ball.radius))
        if self.state == "ready":
            self._draw_ready(surface)
        elif self.state == "paused":
            self._draw_overlay(surface, "PAUSED")
            self.pause_menu.draw(surface)
        elif self.state == "over":
            self._draw_over(surface)

    def _dim_arena(self, surface: pygame.Surface) -> None:
        overlay = pygame.Surface(ARENA.size, pygame.SRCALPHA)
        overlay.fill((8, 10, 20, 205))
        surface.blit(overlay, ARENA.topleft)

    def _draw_overlay(self, surface: pygame.Surface, title: str) -> None:
        self._dim_arena(surface)
        draw_text(surface, title, 64, C.TEXT, (C.WINDOW_SIZE[0] // 2, 190), "center", bold=True)

    def _draw_ready(self, surface: pygame.Surface) -> None:
        self._dim_arena(surface)
        cx = C.WINDOW_SIZE[0] // 2
        draw_text(surface, "CHOOSE DIFFICULTY", 36, C.TEXT, (cx, 205), "center", bold=True)
        draw_text(surface, "Left/Right or 1-2-3 or click", 20, C.MUTED, (cx, 250), "center")
        names = list(DIFFICULTIES)
        for i, button in enumerate(self.diff_buttons):
            button.draw(surface, selected=(names[i] == self.difficulty_key))
        draw_text(surface, "You control the LEFT paddle with W/S or the Up/Down arrows.",
                  22, C.TEXT, (cx, 440), "center")
        draw_text(surface, "The AI predicts where the ball will arrive, including wall bounces.",
                  20, C.MUTED, (cx, 475), "center")
        draw_text(surface, "Press SPACE or ENTER to start   -   Esc: main menu", 26, C.GREEN,
                  (cx, 545), "center", bold=True)

    def _draw_over(self, surface: pygame.Surface) -> None:
        self._dim_arena(surface)
        cx = C.WINDOW_SIZE[0] // 2
        won = self.world.winner == "left"
        draw_text(surface, "YOU WIN!" if won else "THE AI WINS", 72,
                  C.GREEN if won else C.RED, (cx, 260), "center", bold=True)
        draw_text(surface, f"Final score  {self.world.score_left} - {self.world.score_right}",
                  34, C.TEXT, (cx, 340), "center")
        draw_text(surface, "SPACE / ENTER: play again   -   Esc: main menu", 26, C.YELLOW,
                  (cx, 450), "center", bold=True)
