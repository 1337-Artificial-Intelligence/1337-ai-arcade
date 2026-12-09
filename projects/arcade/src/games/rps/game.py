"""Rock Paper Scissors scene: webcam preview, countdown, result screen."""
from __future__ import annotations

from typing import Callable

import pygame

from src import config as C
from src.core.scene_manager import Scene, SceneManager
from src.games.rps.gesture_recognizer import GesturePrediction, classify_landmarks
from src.games.rps.hand_tracker import FrameResult, HandTracker, TrackerStatus
from src.games.rps.round_manager import Phase, RoundManager
from src.games.rps.rules import Move, Outcome
from src.ui.widgets import (Button, draw_background, draw_panel, draw_text,
                            draw_wrapped)

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
                    (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
CAMERA_RECT = pygame.Rect(40, 100, 720, 540)
SIDE_RECT = pygame.Rect(790, 100, 450, 540)
OUTCOME_COLORS = {Outcome.WIN: C.GREEN, Outcome.LOSE: C.RED, Outcome.DRAW: C.YELLOW}
OUTCOME_TEXT = {Outcome.WIN: "YOU WIN!", Outcome.LOSE: "COMPUTER WINS", Outcome.DRAW: "DRAW"}


def draw_move_icon(surface: pygame.Surface, move: Move | None, center: tuple[int, int],
                   size: int, color: tuple[int, int, int]) -> None:
    """Simple vector icons so the game needs no image assets."""
    cx, cy = center
    r = size // 2
    if move is None:
        draw_text(surface, "?", size, C.MUTED, center, "center", bold=True)
    elif move == Move.ROCK:
        pygame.draw.circle(surface, color, center, r)
        pygame.draw.circle(surface, C.BG, center, r, 3)
        for dx in (-r // 3, 0, r // 3):
            pygame.draw.line(surface, C.BG, (cx + dx, cy - r // 2), (cx + dx, cy - r // 6), 3)
    elif move == Move.PAPER:
        rect = pygame.Rect(0, 0, int(size * 0.8), size)
        rect.center = center
        pygame.draw.rect(surface, color, rect, border_radius=8)
        for i in range(1, 5):
            y = rect.top + i * rect.height // 5
            pygame.draw.line(surface, C.BG, (rect.left + 10, y), (rect.right - 10, y), 3)
    else:  # scissors
        pygame.draw.line(surface, color, (cx - r, cy - r), (cx + r // 3, cy + r // 3), 8)
        pygame.draw.line(surface, color, (cx + r, cy - r), (cx - r // 3, cy + r // 3), 8)
        pygame.draw.circle(surface, color, (cx - r // 2, cy + r - 6), r // 3, 5)
        pygame.draw.circle(surface, color, (cx + r // 2, cy + r - 6), r // 3, 5)


class RPSScene(Scene):
    def __init__(self, manager: SceneManager,
                 tracker_factory: Callable[[], HandTracker] = HandTracker) -> None:
        super().__init__(manager)
        self.tracker = tracker_factory()
        self.round = RoundManager()
        self.demo_mode = False
        self.show_landmarks = True
        self._time = 0.0
        self._last_seq = -1
        self._frame_surface: pygame.Surface | None = None
        self._frame_size = (1, 1)
        self._landmarks = None
        self._live: GesturePrediction | None = None
        self._hand_visible = False
        self._last_frame_time = 0.0
        x, w = SIDE_RECT.x + 20, SIDE_RECT.width - 40
        self.buttons = [
            Button((x, 470, w, 40), "Start / next round  (Space)", self._start_or_next,
                   accent=C.CYAN, size=22),
            Button((x, 518, w, 40), "Reset score  (X)", self._reset, accent=C.YELLOW, size=22),
            Button((x, 566, w, 40), "Back to menu  (Esc)", self._menu, accent=C.RED, size=22),
        ]

    # --------------------------------------------------------------- lifecycle
    def on_enter(self) -> None:
        self.tracker.start()

    def on_exit(self) -> None:
        self.tracker.stop()  # releases the camera

    # ----------------------------------------------------------------- actions
    def _menu(self) -> None:
        self.manager.switch("menu")

    def _reset(self) -> None:
        self.round.reset_score()

    def _start_or_next(self) -> None:
        if self.round.phase == Phase.RESULT:
            self.round.next_round()
            return
        if self.round.phase == Phase.READY:
            if self.demo_mode and not self._camera_ok():
                self.round.message = "Demo mode: press 1 (rock), 2 (paper) or 3 (scissors)."
                return
            self.round.start_round(hand_visible=self._hand_visible)

    def _camera_ok(self) -> bool:
        return self.tracker.status == TrackerStatus.RUNNING

    def _manual(self, move: Move) -> None:
        if self.round.phase != Phase.COUNTDOWN:
            self.round.play_manual(move)

    # ------------------------------------------------------------------ events
    def handle_event(self, event: pygame.event.Event) -> None:
        for button in self.buttons:
            if button.handle_event(event):
                return
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self._menu()
        elif event.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
            self._start_or_next()
        elif event.key == pygame.K_x:
            self._reset()
        elif event.key == pygame.K_l:
            self.show_landmarks = not self.show_landmarks
        elif event.key == pygame.K_d:
            self.demo_mode = not self.demo_mode
        elif self._demo_active():
            keys = {pygame.K_1: Move.ROCK, pygame.K_2: Move.PAPER, pygame.K_3: Move.SCISSORS}
            if event.key in keys:
                self._manual(keys[event.key])

    def _demo_active(self) -> bool:
        return self.demo_mode or not self._camera_ok()

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        self._time += dt
        frame = self.tracker.latest()
        if frame is not None and frame.sequence != self._last_seq:
            self._on_new_frame(frame)
        if self._live is not None and self._time - self._last_frame_time > 1.0:
            self._hand_visible, self._live, self._landmarks = False, None, None  # stalled camera
        self.round.update(dt)

    def _on_new_frame(self, frame: FrameResult) -> None:
        self._last_seq = frame.sequence
        self._last_frame_time = self._time
        h, w = frame.frame_rgb.shape[:2]
        self._frame_size = (w, h)
        self._frame_surface = pygame.image.frombuffer(frame.frame_rgb.tobytes(), (w, h), "RGB")
        self._landmarks = frame.landmarks
        if frame.landmarks is None:
            self._hand_visible = False
            self._live = None
            self.round.feed(None)
        else:
            self._hand_visible = True
            self._live = classify_landmarks(frame.landmarks)
            self.round.feed(self._live)

    # -------------------------------------------------------------------- draw
    def draw(self, surface: pygame.Surface) -> None:
        draw_background(surface, self._time)
        draw_text(surface, "ROCK  PAPER  SCISSORS", 40, C.CYAN, (40, 30), bold=True)
        draw_text(surface, "Esc: menu", 20, C.MUTED, (1240, 42), "topright")
        self._draw_camera(surface)
        self._draw_side(surface)

    def _draw_camera(self, surface: pygame.Surface) -> None:
        draw_panel(surface, CAMERA_RECT, border=C.CYAN)
        inner = CAMERA_RECT.inflate(-12, -12)
        status = self.tracker.status
        if self._frame_surface is not None and status == TrackerStatus.RUNNING:
            fw, fh = self._frame_size
            scale = min(inner.width / fw, inner.height / fh)
            size = (int(fw * scale), int(fh * scale))
            image = pygame.transform.smoothscale(self._frame_surface, size)
            rect = image.get_rect(center=inner.center)
            surface.blit(image, rect)
            if self.show_landmarks and self._landmarks is not None:
                pts = [(rect.x + float(p[0]) * scale, rect.y + float(p[1]) * scale)
                       for p in self._landmarks]
                for a, b in HAND_CONNECTIONS:
                    pygame.draw.line(surface, C.CYAN, pts[a], pts[b], 2)
                for p in pts:
                    pygame.draw.circle(surface, C.MAGENTA, p, 4)
            badge = "HAND DETECTED" if self._hand_visible else "NO HAND DETECTED"
            color = C.GREEN if self._hand_visible else C.RED
            draw_text(surface, badge, 22, color, (rect.x + 14, rect.y + 12), bold=True)
            if self.round.phase == Phase.COUNTDOWN:
                label = self.round.countdown_label
                # top-right corner, so the big number never hides the hand
                draw_text(surface, label, 110 if label != "SHOOT!" else 64, C.YELLOW,
                          (rect.right - 110, rect.y + 70), "center", bold=True)
        else:
            self._draw_camera_placeholder(surface, inner, status)

    def _draw_camera_placeholder(self, surface, inner, status) -> None:
        if status in (TrackerStatus.STARTING, TrackerStatus.STOPPED):
            draw_text(surface, "Starting camera...", 34, C.TEXT, inner.center, "center")
            return
        draw_text(surface, "Camera unavailable", 36, C.RED, (inner.centerx, inner.y + 120),
                  "center", bold=True)
        draw_wrapped(surface, self.tracker.message, 22, C.TEXT,
                     (inner.x + 40, inner.y + 175), inner.width - 80)
        draw_wrapped(surface,
                     "Check that a webcam is connected and that no other app is using it. "
                     "On Linux make sure your user can read /dev/video0.\n\n"
                     "DEMO MODE is on: press 1 = Rock, 2 = Paper, 3 = Scissors to play "
                     "against the computer without a camera.",
                     20, C.MUTED, (inner.x + 40, inner.y + 270), inner.width - 80)

    def _draw_side(self, surface: pygame.Surface) -> None:
        draw_panel(surface, SIDE_RECT, border=C.MAGENTA)
        s = self.round.score
        cx = SIDE_RECT.centerx
        draw_text(surface, "SCORE", 20, C.MUTED, (cx, SIDE_RECT.y + 22), "center")
        draw_text(surface, f"YOU {s.player}  -  {s.computer} CPU", 38, C.TEXT,
                  (cx, SIDE_RECT.y + 58), "center", bold=True)
        draw_text(surface, f"Draws: {s.draws}    Rounds: {s.rounds}", 20, C.MUTED,
                  (cx, SIDE_RECT.y + 94), "center")

        y = SIDE_RECT.y + 120
        if self._demo_active():
            draw_text(surface, "DEMO MODE: keys 1 / 2 / 3", 20, C.YELLOW, (cx, y), "center", bold=True)
        elif self._live is not None and self._live.move is not None:
            draw_text(surface, f"Seeing: {self._live.move.label} ({self._live.confidence:.0%})",
                      22, C.GREEN, (cx, y), "center")
        elif self._hand_visible:
            draw_text(surface, "Seeing: unclear gesture", 22, C.YELLOW, (cx, y), "center")
        else:
            draw_text(surface, "No hand detected", 22, C.RED, (cx, y), "center")

        res = self.round.result
        if self.round.phase == Phase.RESULT and res is not None:
            color = OUTCOME_COLORS[res.outcome]
            draw_text(surface, "YOU", 18, C.MUTED, (SIDE_RECT.x + 115, 262), "center")
            draw_text(surface, "COMPUTER", 18, C.MUTED, (SIDE_RECT.right - 115, 262), "center")
            draw_move_icon(surface, res.player, (SIDE_RECT.x + 115, 322), 80, C.CYAN)
            draw_move_icon(surface, res.computer, (SIDE_RECT.right - 115, 322), 80, C.MAGENTA)
            draw_text(surface, "vs", 26, C.MUTED, (cx, 322), "center")
            draw_text(surface, res.player.label, 22, C.TEXT, (SIDE_RECT.x + 115, 385), "center")
            draw_text(surface, res.computer.label, 22, C.TEXT, (SIDE_RECT.right - 115, 385), "center")
            draw_text(surface, OUTCOME_TEXT[res.outcome], 40, color, (cx, 430), "center", bold=True)
        elif self.round.phase == Phase.COUNTDOWN:
            draw_text(surface, self.round.countdown_label, 90, C.YELLOW, (cx, 330), "center", bold=True)
            draw_wrapped(surface, self.round.message, 20, C.MUTED, (SIDE_RECT.x + 30, 410),
                         SIDE_RECT.width - 60)
        else:
            text = self.round.message
            if self._demo_active() and text == RoundManager.DEFAULT_READY:
                text = "Press 1 (rock), 2 (paper) or 3 (scissors) to play a round."
            draw_wrapped(surface, text, 24, C.TEXT, (SIDE_RECT.x + 30, 235), SIDE_RECT.width - 60)
            draw_wrapped(surface,
                         "Rules: rock beats scissors, scissors beats paper, paper beats rock.\n"
                         "Keep one hand clearly in view. Only one gesture is counted per round.",
                         18, C.MUTED, (SIDE_RECT.x + 30, 335), SIDE_RECT.width - 60)
        for button in self.buttons:
            button.draw(surface)
        draw_text(surface, "L: landmarks   D: demo mode   Ctrl+Q: quit app", 16, C.MUTED,
                  (cx, SIDE_RECT.bottom - 16), "center")
