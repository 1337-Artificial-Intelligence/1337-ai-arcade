"""One central scene manager: the whole app has a single event/update/draw loop."""
from __future__ import annotations

from typing import Callable

import pygame

from src import config as C


class Scene:
    """Base class for every screen (menu and games)."""

    def __init__(self, manager: "SceneManager") -> None:
        self.manager = manager

    def on_enter(self) -> None:
        """Called once when the scene becomes active."""

    def on_exit(self) -> None:
        """Called once when leaving. Release cameras / microphones / threads here."""

    def handle_event(self, event: pygame.event.Event) -> None:
        pass

    def update(self, dt: float) -> None:
        pass

    def draw(self, surface: pygame.Surface) -> None:
        pass


class SceneManager:
    def __init__(self, sfx=None) -> None:
        self.sfx = sfx
        self._factories: dict[str, Callable[["SceneManager"], Scene]] = {}
        self.current: Scene | None = None
        self.current_name: str | None = None
        self.quit_requested = False
        self._pending: str | None = None
        self._fade = 0.0
        self._error: str | None = None

    # ---------------------------------------------------------- registration
    def register(self, name: str, factory: Callable[["SceneManager"], Scene]) -> None:
        self._factories[name] = factory

    def switch(self, name: str) -> None:
        """Request a scene change. It is applied at the start of the next update
        so a scene is never destroyed in the middle of its own event handler."""
        self._pending = name

    def quit(self) -> None:
        self.quit_requested = True

    @property
    def last_error(self) -> str | None:
        return self._error

    def apply_pending(self) -> None:
        if self._pending is None:
            return
        name, self._pending = self._pending, None
        if self.current is not None:
            try:
                self.current.on_exit()
            except Exception as exc:  # never let cleanup crash the arcade
                print(f"[scene] error while leaving {self.current_name}: {exc}")
            self.current = None
        try:
            scene = self._factories[name](self)
            scene.on_enter()
        except Exception as exc:
            # A broken game must not take the whole arcade down: go back to the menu.
            print(f"[scene] could not open '{name}': {exc!r}")
            self._error = f"Could not open {name}: {exc}"
            if name != "menu":
                self._pending = "menu"
                return
            raise
        self.current, self.current_name = scene, name
        self._fade = C.FADE_TIME

    # ----------------------------------------------------------- loop hooks
    def handle_event(self, event: pygame.event.Event) -> None:
        if self.current is not None:
            self.current.handle_event(event)

    def update(self, dt: float) -> None:
        self.apply_pending()
        if self.current is not None:
            self.current.update(dt)
        self._fade = max(0.0, self._fade - dt)

    def draw(self, surface: pygame.Surface) -> None:
        if self.current is not None:
            self.current.draw(surface)
        if self._fade > 0:
            overlay = pygame.Surface(surface.get_size())
            overlay.set_alpha(int(255 * self._fade / C.FADE_TIME))
            surface.blit(overlay, (0, 0))

    def shutdown(self) -> None:
        if self.current is not None:
            try:
                self.current.on_exit()
            except Exception as exc:
                print(f"[scene] error during shutdown: {exc}")
            self.current = None
