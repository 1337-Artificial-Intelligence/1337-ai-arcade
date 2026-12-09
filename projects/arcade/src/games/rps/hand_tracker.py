"""Webcam capture + MediaPipe hand landmark detection in a background thread.

Pipeline:  cv2.VideoCapture -> (mirror) -> RGB -> MediaPipe Hands -> 21 landmarks.
The Pygame loop only reads the most recent result, so it never blocks on the
camera or the model.

Two MediaPipe back-ends are supported:
  * legacy ``mp.solutions.hands`` (mediapipe <= 0.10.21, model bundled in the wheel)
  * Tasks API ``HandLandmarker`` (newer mediapipe; needs models/hand_landmarker.task,
    download it with ``make hand-model``)
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol

import numpy as np

from src import config as C


class TrackerStatus(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    NO_CAMERA = "no_camera"
    ERROR = "error"


@dataclass(frozen=True)
class FrameResult:
    sequence: int
    frame_rgb: np.ndarray            # H x W x 3, uint8
    landmarks: np.ndarray | None     # 21 x 2 in *pixel* coordinates of frame_rgb


class Detector(Protocol):
    def detect(self, rgb: np.ndarray) -> np.ndarray | None: ...
    def close(self) -> None: ...


class MediaPipeDetector:
    """Wraps whichever MediaPipe hand API is available."""

    def __init__(self) -> None:
        import mediapipe as mp  # imported lazily: the arcade works without it

        self._hands = None
        self._landmarker = None
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=1, model_complexity=0,
                min_detection_confidence=0.6, min_tracking_confidence=0.5)
        else:
            if not C.HAND_MODEL_PATH.is_file():
                raise RuntimeError(
                    "Hand model file missing. Run `make hand-model` "
                    "(or install mediapipe<0.10.22, see README).")
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(C.HAND_MODEL_PATH)),
                running_mode=vision.RunningMode.IMAGE, num_hands=1,
                min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
            self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb: np.ndarray) -> np.ndarray | None:
        h, w = rgb.shape[:2]
        points = None
        if self._hands is not None:
            result = self._hands.process(rgb)
            if result.multi_hand_landmarks:
                points = result.multi_hand_landmarks[0].landmark
        else:
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                   data=np.ascontiguousarray(rgb))
            result = self._landmarker.detect(image)
            if result.hand_landmarks:
                points = result.hand_landmarks[0]
        if points is None:
            return None
        return np.array([[p.x * w, p.y * h] for p in points], dtype=float)

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
        if self._landmarker is not None:
            self._landmarker.close()


class HandTracker:
    def __init__(self, camera_index: int = C.CAMERA_INDEX, mirror: bool = C.MIRROR_CAMERA,
                 detector_factory: Callable[[], Detector] = MediaPipeDetector) -> None:
        self.camera_index = camera_index
        self.mirror = mirror
        self._detector_factory = detector_factory
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._status = TrackerStatus.STOPPED
        self._message = "Camera not started"
        self._latest: FrameResult | None = None
        self._sequence = 0

    # ---------------------------------------------------------------- public
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._set_status(TrackerStatus.STARTING, "Starting camera...")
        self._thread = threading.Thread(target=self._run, name="hand-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread and release the camera. Safe to call repeatedly."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self._thread = None
        with self._lock:
            self._latest = None
            if self._status in (TrackerStatus.STARTING, TrackerStatus.RUNNING):
                self._status, self._message = TrackerStatus.STOPPED, "Camera stopped"

    @property
    def status(self) -> TrackerStatus:
        with self._lock:
            return self._status

    @property
    def message(self) -> str:
        with self._lock:
            return self._message

    def latest(self) -> FrameResult | None:
        with self._lock:
            return self._latest

    # -------------------------------------------------------------- internals
    def _set_status(self, status: TrackerStatus, message: str) -> None:
        with self._lock:
            self._status, self._message = status, message

    def _run(self) -> None:
        detector: Detector | None = None
        cap = None
        try:
            try:
                detector = self._detector_factory()
            except Exception as exc:
                self._set_status(TrackerStatus.ERROR, f"Hand tracking unavailable: {exc}")
                return
            try:
                import cv2
            except Exception as exc:
                self._set_status(TrackerStatus.ERROR, f"OpenCV unavailable: {exc}")
                return
            cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                self._set_status(TrackerStatus.NO_CAMERA,
                                 "No webcam found (or permission denied).")
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.CAMERA_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.CAMERA_SIZE[1])
            self._set_status(TrackerStatus.RUNNING, "Camera ready")
            failures = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures > 40:
                        self._set_status(TrackerStatus.ERROR, "Camera stopped sending frames.")
                        return
                    time.sleep(0.03)
                    continue
                failures = 0
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                try:
                    landmarks = detector.detect(rgb)
                except Exception as exc:
                    self._set_status(TrackerStatus.ERROR, f"Hand detection failed: {exc}")
                    return
                self._sequence += 1
                result = FrameResult(self._sequence, rgb, landmarks)
                with self._lock:
                    self._latest = result
        except Exception as exc:  # last line of defence: never kill the game
            self._set_status(TrackerStatus.ERROR, f"Camera error: {exc}")
        finally:
            if cap is not None:
                cap.release()
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass
