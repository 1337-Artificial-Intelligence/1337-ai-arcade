"""Tiny procedural sound effects (no audio files needed). Fails silently without audio."""
from __future__ import annotations

import numpy as np
import pygame


class SoundEffects:
    def __init__(self) -> None:
        self.enabled = False
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2)
            self._sounds = {
                "paddle": self._tone(440, 0.06),
                "wall": self._tone(280, 0.05),
                "score": self._tone(660, 0.25, end_freq=330),
                "win": self._tone(520, 0.5, end_freq=1040),
                "click": self._tone(900, 0.04, volume=0.15),
            }
            self.enabled = True
        except Exception:  # no audio device, SDL dummy driver, ...
            self.enabled = False

    @staticmethod
    def _tone(freq: float, duration: float, end_freq: float | None = None,
              volume: float = 0.22) -> pygame.mixer.Sound:
        rate, _fmt, channels = pygame.mixer.get_init()
        n = int(rate * duration)
        freqs = np.linspace(freq, end_freq if end_freq else freq, n)
        phase = np.cumsum(2 * np.pi * freqs / rate)
        wave = np.sign(np.sin(phase)) * 0.6 + np.sin(phase) * 0.4  # soft square
        envelope = np.linspace(1.0, 0.0, n) ** 1.5
        data = (wave * envelope * volume * 32767).astype(np.int16)
        if channels == 2:
            data = np.column_stack([data, data])
        return pygame.sndarray.make_sound(np.ascontiguousarray(data))

    def play(self, name: str) -> None:
        if not self.enabled:
            return
        sound = self._sounds.get(name)
        if sound is not None:
            try:
                sound.play()
            except pygame.error:
                pass
