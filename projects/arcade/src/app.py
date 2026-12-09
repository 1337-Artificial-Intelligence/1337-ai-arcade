"""The application: one window, one loop, one scene manager."""
from __future__ import annotations

import pygame

from src import config as C
from src.core.scene_manager import SceneManager
from src.utils.asset_loader import load_font, load_image_optional
from src.utils.sfx import SoundEffects


def _make_menu(manager):
    from src.ui.menu import MenuScene
    return MenuScene(manager)


def _make_rps(manager):
    from src.games.rps.game import RPSScene
    return RPSScene(manager)


def _make_pong(manager):
    from src.games.pong.game import PongScene
    return PongScene(manager)


def _make_sound(manager):
    from src.games.sound_guess.game import SoundGuessScene
    return SoundGuessScene(manager)


class App:
    def __init__(self, fullscreen: bool = False) -> None:
        pygame.init()
        load_font.cache_clear()  # fonts from a previous pygame session are invalid
        flags = pygame.SCALED | pygame.RESIZABLE
        if fullscreen:
            flags |= pygame.FULLSCREEN
        try:
            self.screen = pygame.display.set_mode(C.WINDOW_SIZE, flags)
        except pygame.error:
            self.screen = pygame.display.set_mode(C.WINDOW_SIZE)
        pygame.display.set_caption(C.TITLE)
        icon = load_image_optional("images", "icon.png")
        if icon is not None:
            pygame.display.set_icon(icon)
        self.clock = pygame.time.Clock()
        self.sfx = SoundEffects()
        self.scenes = SceneManager(self.sfx)
        self.scenes.register("menu", _make_menu)
        self.scenes.register("rps", _make_rps)
        self.scenes.register("pong", _make_pong)
        self.scenes.register("sound", _make_sound)
        self.scenes.switch("menu")
        self.scenes.apply_pending()

    def step(self, dt: float) -> bool:
        """Run one frame. Returns False when the app should close."""
        dt = min(dt, C.MAX_DT)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.scenes.quit()
            elif (event.type == pygame.KEYDOWN and event.key == pygame.K_q
                  and event.mod & pygame.KMOD_CTRL):
                self.scenes.quit()
            else:
                self.scenes.handle_event(event)
        self.scenes.update(dt)
        self.scenes.draw(self.screen)
        pygame.display.flip()
        return not self.scenes.quit_requested

    def run(self) -> None:
        try:
            while self.step(self.clock.tick(C.FPS) / 1000.0):
                pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.scenes.shutdown()
        load_font.cache_clear()
        pygame.quit()
