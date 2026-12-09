"""Microphone access (sounddevice). Recording runs in a worker thread."""
from __future__ import annotations

import threading
import time
from enum import Enum

import numpy as np

from src import config as C
from src.utils.audio_io import resample

INSTALL_HINT = "On Debian/Ubuntu install PortAudio with: sudo apt install libportaudio2"


def check_microphone() -> tuple[bool, str]:
    """Return (available, description-or-error-message)."""
    try:
        import sounddevice as sd
    except Exception as exc:  # ImportError, or OSError when PortAudio is missing
        return False, f"Audio library not available ({exc}). {INSTALL_HINT}"
    try:
        info = sd.query_devices(kind="input")
        return True, str(info["name"])
    except Exception:
        return False, "No microphone found. Plug one in and check the system sound settings."


def record_clip(duration: float = C.AUDIO_DURATION, sample_rate: int = C.AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Blocking recording of a fixed-length mono clip at ``sample_rate``.
    Falls back to the device's native rate (and resamples) if 16 kHz is refused."""
    import sounddevice as sd

    try:
        audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1,
                       dtype="float32")
        sd.wait()
        return audio[:, 0].copy()
    except sd.PortAudioError:
        native = int(sd.query_devices(kind="input")["default_samplerate"])
        audio = sd.rec(int(duration * native), samplerate=native, channels=1, dtype="float32")
        sd.wait()
        return resample(audio[:, 0].copy(), native, sample_rate)


class RecorderState(Enum):
    IDLE = "idle"
    RECORDING = "recording"
    DONE = "done"
    ERROR = "error"


class MicrophoneRecorder:
    def __init__(self, duration: float = C.AUDIO_DURATION,
                 sample_rate: int = C.AUDIO_SAMPLE_RATE) -> None:
        self.duration = duration
        self.sample_rate = sample_rate
        self.state = RecorderState.IDLE
        self.samples: np.ndarray | None = None
        self.error: str = ""
        self._started = 0.0
        self._cancelled = False
        self._thread: threading.Thread | None = None

    @property
    def progress(self) -> float:
        if self.state != RecorderState.RECORDING:
            return 1.0 if self.state == RecorderState.DONE else 0.0
        return min(1.0, (time.monotonic() - self._started) / self.duration)

    def start(self) -> bool:
        if self.state == RecorderState.RECORDING:
            return False
        self.state, self.samples, self.error, self._cancelled = RecorderState.RECORDING, None, "", False
        self._started = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="mic-recorder", daemon=True)
        self._thread.start()
        return True

    def _run(self) -> None:
        try:
            samples = record_clip(self.duration, self.sample_rate)
            if self._cancelled:
                self.state = RecorderState.IDLE
            else:
                self.samples = samples
                self.state = RecorderState.DONE
        except Exception as exc:
            self.error = f"Recording failed: {exc}"
            self.state = RecorderState.ERROR

    def cancel(self) -> None:
        """Stop recording and release the microphone."""
        self._cancelled = True
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        if self.state == RecorderState.RECORDING:
            self.state = RecorderState.IDLE
