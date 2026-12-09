"""Guess the Animal Sound scene: target -> record -> classify -> result."""
from __future__ import annotations

import random
import threading
from enum import Enum

import pygame

from src import config as C
from src.core.scene_manager import Scene, SceneManager
from src.games.sound_guess.audio_features import AudioQuality, check_quality
from src.games.sound_guess.recorder import MicrophoneRecorder, RecorderState, check_microphone
from src.games.sound_guess.sound_classifier import (ModelNotFoundError, SoundClassifier,
                                                    SoundPrediction)
from src.ui.widgets import Button, draw_background, draw_panel, draw_text, draw_wrapped

ACCENTS = {"cat": C.YELLOW, "dog": C.CYAN, "cow": C.GREEN, "duck": C.MAGENTA}
PANEL = pygame.Rect(140, 110, 1000, 520)


class Phase(Enum):
    READY = "ready"
    RECORDING = "recording"
    PROCESSING = "processing"
    RESULT = "result"


class _Job(threading.Thread):
    """Runs quality check + classification off the render loop."""

    def __init__(self, classifier: SoundClassifier, samples) -> None:
        super().__init__(daemon=True, name="sound-classify")
        self.classifier, self.samples = classifier, samples
        self.done = False
        self.quality: AudioQuality | None = None
        self.prediction: SoundPrediction | None = None
        self.error = ""

    def run(self) -> None:
        try:
            self.quality = check_quality(self.samples)
            if self.quality.ok:
                self.prediction = self.classifier.predict(self.samples)
        except Exception as exc:
            self.error = f"Could not analyse the sound: {exc}"
        self.done = True


class SoundGuessScene(Scene):
    def __init__(self, manager: SceneManager) -> None:
        super().__init__(manager)
        self.classifier: SoundClassifier | None = None
        self.mic_ok = False
        self.mic_info = ""
        self.model_message = ""
        self.demo_mode = False
        self.recorder = MicrophoneRecorder()
        self.phase = Phase.READY
        self.labels: list[str] = list(C.ANIMALS)
        self.target = random.choice(self.labels)
        self.score = 0
        self.rounds = 0
        self.message = ""
        self.prediction: SoundPrediction | None = None
        self.correct: bool | None = None
        self._job: _Job | None = None
        self._time = 0.0
        self.buttons = [
            Button((160, 560, 300, 50), "Record  (Space)", self._record, accent=C.RED, size=22),
            Button((490, 560, 300, 50), "Next animal  (N)", self._next, accent=C.CYAN, size=22),
            Button((820, 560, 300, 50), "Back to menu  (Esc)", self._menu, accent=C.YELLOW, size=22),
        ]

    # --------------------------------------------------------------- lifecycle
    def on_enter(self) -> None:
        self.mic_ok, self.mic_info = check_microphone()
        try:
            self.classifier = SoundClassifier.load()
            self.labels = list(self.classifier.labels)
        except ModelNotFoundError:
            self.model_message = "No trained model found yet."
        except Exception as exc:
            self.model_message = f"The saved model could not be loaded ({exc}). Retrain it."
        self.demo_mode = not (self.mic_ok and self.classifier is not None)
        self.target = random.choice(self.labels)

    def on_exit(self) -> None:
        self.recorder.cancel()  # release the microphone

    # ----------------------------------------------------------------- actions
    def _menu(self) -> None:
        self.manager.switch("menu")

    def _next(self) -> None:
        if self.phase in (Phase.READY, Phase.RESULT):
            self.target = random.choice([a for a in self.labels if a != self.target] or self.labels)
            self.phase, self.prediction, self.correct, self.message = Phase.READY, None, None, ""

    def _record(self) -> None:
        if self.demo_mode or self.phase not in (Phase.READY, Phase.RESULT):
            return
        self.prediction, self.correct, self.message = None, None, ""
        if self.recorder.start():
            self.phase = Phase.RECORDING

    def _demo_answer(self, label: str) -> None:
        """Demo mode: the player types the 'prediction'. No audio, no AI involved."""
        self.prediction = None
        self.rounds += 1
        self.correct = label == self.target
        if self.correct:
            self.score += C.SOUND_POINTS
        self.message = f"DEMO: you chose {label.upper()}. (No microphone or AI was used.)"
        self.phase = Phase.RESULT

    # ------------------------------------------------------------------ events
    def handle_event(self, event: pygame.event.Event) -> None:
        for button in self.buttons:
            if button.handle_event(event):
                return
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self._menu()
        elif event.key == pygame.K_n:
            self._next()
        elif event.key == pygame.K_d:
            if self.phase != Phase.RECORDING:
                self.demo_mode = not self.demo_mode
        elif event.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
            self._record()
        elif self.demo_mode and pygame.K_1 <= event.key <= pygame.K_9:
            idx = event.key - pygame.K_1
            if idx < len(self.labels) and self.phase in (Phase.READY, Phase.RESULT):
                self._demo_answer(self.labels[idx])

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        self._time += dt
        if self.phase == Phase.RECORDING:
            if self.recorder.state == RecorderState.DONE and self.recorder.samples is not None:
                self._job = _Job(self.classifier, self.recorder.samples)
                self._job.start()
                self.phase = Phase.PROCESSING
            elif self.recorder.state == RecorderState.ERROR:
                self.message = self.recorder.error
                self.phase = Phase.READY
        elif self.phase == Phase.PROCESSING and self._job is not None and self._job.done:
            self._finish(self._job)
            self._job = None

    def _finish(self, job: _Job) -> None:
        self.phase = Phase.RESULT
        if job.error:
            self.message = job.error
        elif job.quality is not None and not job.quality.ok:
            self.message = job.quality.problem or "Try again."
        elif job.prediction is not None:
            self.prediction = job.prediction
            if not job.prediction.confident:
                self.message = "Not sure - try again."  # not counted as a round
            else:
                self.rounds += 1
                self.correct = job.prediction.label == self.target
                if self.correct:
                    self.score += C.SOUND_POINTS
                    self.message = f"Nice! That sounded like a {self.target}."
                else:
                    self.message = f"I heard a {job.prediction.label}, not a {self.target}."

    # -------------------------------------------------------------------- draw
    def draw(self, surface: pygame.Surface) -> None:
        draw_background(surface, self._time)
        draw_text(surface, "GUESS THE ANIMAL SOUND", 40, C.GREEN, (40, 30), bold=True)
        draw_text(surface, f"Score {self.score}   Rounds {self.rounds}", 22, C.TEXT, (1240, 42), "topright")
        draw_panel(surface, PANEL, border=C.GREEN)
        cx = PANEL.centerx
        if self.classifier is None and not self.demo_mode:
            self._draw_setup(surface)
        else:
            accent = ACCENTS.get(self.target, C.CYAN)
            draw_text(surface, "Imitate a", 28, C.MUTED, (cx, 150), "center")
            draw_text(surface, self.target.upper(), 96, accent, (cx, 225), "center", bold=True)
            hint = C.ANIMAL_HINTS.get(self.target, "")
            draw_text(surface, f'Try saying "{hint}"', 24, C.MUTED, (cx, 295), "center")
            self._draw_state(surface)
        for i, button in enumerate(self.buttons):
            if i == 0 and (self.demo_mode or self.classifier is None):
                continue  # recording is only possible with a mic and a trained model
            button.draw(surface)
        info = self.mic_info if len(self.mic_info) <= 48 else self.mic_info[:45] + "..."
        footer = ("DEMO MODE - keyboard only, no AI" if self.demo_mode else f"Microphone: {info}")
        draw_text(surface, footer + "   |   D: demo mode on/off", 18,
                  C.YELLOW if self.demo_mode else C.MUTED, (cx, 662), "center")

    def _draw_setup(self, surface: pygame.Surface) -> None:
        x = PANEL.x + 50
        draw_text(surface, "Setup needed", 40, C.YELLOW, (x, 150), bold=True)
        lines = []
        if not self.classifier:
            lines.append(f"{self.model_message} The sound game needs a trained model:")
            lines.append("1. Record your imitations:  make collect-audio SPEAKER=yourname\n"
                         "2. Train the classifier:      make train-audio")
        if not self.mic_ok:
            lines.append(f"Microphone: {self.mic_info}")
        lines.append("Press D for DEMO MODE to try the game flow with the keyboard (no AI is used).")
        draw_wrapped(surface, "\n\n".join(lines), 22, C.TEXT, (x, 215), PANEL.width - 100)

    def _draw_state(self, surface: pygame.Surface) -> None:
        cx, y = PANEL.centerx, 345
        if self.phase == Phase.READY:
            msg = self.message or ("Demo: press 1-%d to 'answer'" % len(self.labels)
                                   if self.demo_mode else "Press SPACE and imitate the animal!")
            draw_text(surface, msg, 28, C.TEXT, (cx, y + 20), "center")
        elif self.phase == Phase.RECORDING:
            blink = int(self._time * 3) % 2 == 0
            if blink:
                pygame.draw.circle(surface, C.RED, (cx - 110, y + 20), 14)
            draw_text(surface, "RECORDING...", 32, C.RED, (cx, y + 20), "center", bold=True)
            bar = pygame.Rect(cx - 250, y + 70, 500, 22)
            pygame.draw.rect(surface, C.PANEL_LIGHT, bar, border_radius=10)
            fill = bar.copy()
            fill.width = int(bar.width * self.recorder.progress)
            pygame.draw.rect(surface, C.RED, fill, border_radius=10)
        elif self.phase == Phase.PROCESSING:
            dots = "." * (1 + int(self._time * 3) % 3)
            draw_text(surface, "Analysing your sound" + dots, 32, C.YELLOW, (cx, y + 40), "center")
        else:
            self._draw_result(surface, cx, y)

    def _draw_result(self, surface: pygame.Surface, cx: int, y: int) -> None:
        color = C.GREEN if self.correct else (C.RED if self.correct is False else C.YELLOW)
        draw_text(surface, self.message, 28, color, (cx, y + 5), "center", bold=True)
        pred = self.prediction
        if pred is None:
            return
        draw_text(surface, f"Best guess: {pred.label.upper()}  ({pred.confidence:.0%} confident - "
                           "a guess, not a guarantee)", 20, C.MUTED, (cx, y + 42), "center")
        by = y + 72
        for label, p in sorted(pred.probabilities.items(), key=lambda kv: -kv[1]):
            draw_text(surface, label, 18, C.TEXT, (cx - 260, by), "topright")
            bar = pygame.Rect(cx - 245, by + 3, 420, 14)
            pygame.draw.rect(surface, C.PANEL_LIGHT, bar, border_radius=6)
            fill = bar.copy()
            fill.width = max(2, int(bar.width * p))
            pygame.draw.rect(surface, ACCENTS.get(label, C.CYAN), fill, border_radius=6)
            draw_text(surface, f"{p:.0%}", 16, C.MUTED, (cx + 185, by), "topleft")
            by += 24
