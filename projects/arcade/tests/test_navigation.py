import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from src.app import App
from src.games.rps.game import RPSScene
from src.games.rps.hand_tracker import HandTracker


class FakeTracker(HandTracker):
    """Tracker that records start/stop calls and never touches a camera."""
    def __init__(self):
        super().__init__()
        self.started = self.stopped = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1


def press(app, key, frames=2):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode=""))
    for _ in range(frames):
        app.step(1 / 60)


@pytest.fixture()
def app():
    a = App()
    yield a
    a.shutdown()


@pytest.mark.parametrize("key,name", [(pygame.K_1, "rps"), (pygame.K_2, "pong"), (pygame.K_3, "sound")])
def test_menu_to_game_and_back(app, key, name):
    assert app.scenes.current_name == "menu"
    press(app, key)
    assert app.scenes.current_name == name
    for _ in range(20):
        app.step(1 / 60)
    press(app, pygame.K_ESCAPE)
    assert app.scenes.current_name == "menu"


def test_rps_camera_released_on_exit_and_restart_is_clean():
    from src.core.scene_manager import SceneManager
    manager = SceneManager()
    trackers = []

    def factory(m):
        tracker = FakeTracker()
        trackers.append(tracker)
        return RPSScene(m, tracker_factory=lambda: tracker)

    manager.register("rps", factory)
    manager.register("menu", lambda m: __import__("src.ui.menu", fromlist=["MenuScene"]).MenuScene(m))
    pygame.init()
    pygame.display.set_mode((1280, 720))
    for _ in range(3):  # enter / leave repeatedly
        manager.switch("rps")
        manager.update(0.016)
        manager.switch("menu")
        manager.update(0.016)
    assert len(trackers) == 3
    assert all(t.started == 1 and t.stopped == 1 for t in trackers)
    manager.shutdown()


def test_pong_flow(app):
    press(app, pygame.K_2)
    scene = app.scenes.current
    press(app, pygame.K_3)                 # hard
    assert scene.difficulty_key == "hard"
    press(app, pygame.K_SPACE)
    assert scene.state == "playing"
    for _ in range(30):
        app.step(1 / 60)
    press(app, pygame.K_ESCAPE)
    assert scene.state == "paused"
    press(app, pygame.K_ESCAPE)
    assert scene.state == "playing"
    scene.world.score_left = scene.world.win_score - 1
    scene.world.right.y = 30
    scene.world.ball.x, scene.world.ball.y = 1150, 400
    scene.world.ball.vx, scene.world.ball.vy = 800, 0
    scene.world.serve_timer = 0
    for _ in range(120):
        app.step(1 / 60)
    assert scene.state == "over"
    press(app, pygame.K_SPACE)
    assert scene.state == "playing" and scene.world.score_left == 0


def test_sound_demo_mode_flow(app):
    press(app, pygame.K_3)
    scene = app.scenes.current
    assert scene.demo_mode  # no mic / no model in the test environment
    target = scene.target
    press(app, pygame.K_1 + scene.labels.index(target))
    assert scene.correct is True and scene.score > 0
    press(app, pygame.K_n)
    assert scene.target != target and scene.phase.value == "ready"


def test_rps_demo_mode_without_camera(app):
    press(app, pygame.K_1)
    scene = app.scenes.current
    press(app, pygame.K_2)
    assert scene.round.score.rounds == 1
    press(app, pygame.K_ESCAPE)
    assert app.scenes.current_name == "menu"


def test_broken_scene_falls_back_to_menu(app):
    def boom(manager):
        raise RuntimeError("boom")
    app.scenes.register("pong", boom)
    press(app, pygame.K_2, frames=4)
    assert app.scenes.current_name == "menu"
