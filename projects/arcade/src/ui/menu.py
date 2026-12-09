"""Home menu with the three games."""
from __future__ import annotations

import math

import pygame

from src import config as C
from src.core.scene_manager import Scene, SceneManager
from src.ui.widgets import MenuItem, VerticalMenu, draw_background, draw_text


class MenuScene(Scene):
    def __init__(self, manager: SceneManager) -> None:
        super().__init__(manager)
        self._time = 0.0
        items = [
            MenuItem("1   Rock Paper Scissors", lambda: self._open("rps"),
                     "Show a hand gesture to your webcam", C.CYAN),
            MenuItem("2   AI Pong", lambda: self._open("pong"),
                     "Beat a paddle that predicts the ball", C.MAGENTA),
            MenuItem("3   Guess the Sound", lambda: self._open("sound"),
                     "Imitate an animal into your microphone", C.GREEN),
            MenuItem("Quit", self.manager.quit, "", C.RED),
        ]
        self.menu = VerticalMenu(items, C.WINDOW_SIZE[0] // 2, 230, width=640,
                                 item_height=78, gap=14, label_size=32)
        self.menu.buttons[-1].size = 26

    def _open(self, name: str) -> None:
        if self.manager.sfx:
            self.manager.sfx.play("click")
        self.manager.switch(name)

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            hotkeys = {pygame.K_1: "rps", pygame.K_2: "pong", pygame.K_3: "sound"}
            if event.key in hotkeys:
                self._open(hotkeys[event.key])
                return
            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                self.manager.quit()
                return
        self.menu.handle_event(event)

    def update(self, dt: float) -> None:
        self._time += dt

    def draw(self, surface: pygame.Surface) -> None:
        draw_background(surface, self._time)
        cx = surface.get_width() // 2
        pulse = 0.5 + 0.5 * math.sin(self._time * 2.0)
        glow = (int(C.CYAN[0] + (C.MAGENTA[0] - C.CYAN[0]) * pulse * 0.3),
                int(C.CYAN[1] + (C.MAGENTA[1] - C.CYAN[1]) * pulse * 0.3),
                int(C.CYAN[2] + (C.MAGENTA[2] - C.CYAN[2]) * pulse * 0.3))
        draw_text(surface, "AI ARCADE", 92, glow, (cx, 95), "center", bold=True)
        draw_text(surface, "Three games, three kinds of AI: vision, search/prediction, audio",
                  22, C.MUTED, (cx, 160), "center")
        self.menu.draw(surface)
        draw_text(surface, "Up/Down + Enter, mouse, or press 1-3   |   Esc quits   |   Ctrl+Q quits anywhere",
                  18, C.MUTED, (cx, 690), "center")
        if self.manager.last_error:
            draw_text(surface, self.manager.last_error, 20, C.RED, (cx, 655), "center")
