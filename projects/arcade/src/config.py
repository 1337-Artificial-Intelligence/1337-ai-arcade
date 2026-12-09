"""Central configuration: paths, colours, window size and game constants."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"
SOUND_DATASET_DIR = DATA_DIR / "sound_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
SOUND_MODEL_PATH = MODELS_DIR / "sound_classifier.joblib"
SOUND_REPORT_PATH = MODELS_DIR / "sound_classifier_report.json"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"  # only for new MediaPipe
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# ------------------------------------------------------------------- window
TITLE = "AI Arcade"
WINDOW_SIZE = (1280, 720)
FPS = 60
MAX_DT = 0.05  # clamp huge frame gaps (window drag, breakpoints...)
FADE_TIME = 0.25  # seconds, scene fade-in

# ------------------------------------------------------------------ colours
BG = (10, 12, 24)
GRID = (20, 25, 48)
PANEL = (19, 23, 43)
PANEL_LIGHT = (30, 36, 66)
TEXT = (232, 236, 255)
MUTED = (135, 144, 184)
CYAN = (0, 229, 255)
MAGENTA = (255, 64, 200)
GREEN = (80, 255, 150)
YELLOW = (255, 214, 10)
RED = (255, 82, 100)

# ---------------------------------------------------------- Rock Paper Scissors
CAMERA_INDEX = 0
CAMERA_SIZE = (640, 480)
MIRROR_CAMERA = True  # mirrored preview feels natural (like a mirror)
RPS_COUNTDOWN_SECONDS = 3.0
RPS_CAPTURE_WINDOW = 0.8  # the last N seconds of the countdown are sampled
RPS_MIN_SAMPLES = 3
RPS_MIN_AGREEMENT = 0.6
RPS_MIN_CONFIDENCE = 0.5

# --------------------------------------------------------------------- Pong
PONG_ARENA = (1200, 540)
PONG_ARENA_POS = (40, 130)
PONG_WIN_SCORE = 7
PONG_PLAYER_SPEED = 680.0  # px / s
PONG_BALL_START_SPEED = 460.0
PONG_BALL_MAX_SPEED = 920.0
PONG_BALL_SPEEDUP = 1.05  # per paddle hit
PONG_MAX_BOUNCE_ANGLE = 1.05  # radians (~60 degrees)

# ------------------------------------------------------------- Sound guessing
ANIMALS = ("cat", "dog", "cow", "duck")
ANIMAL_HINTS = {"cat": "meow!", "dog": "woof woof!", "cow": "moooo!", "duck": "quack quack!"}
AUDIO_SAMPLE_RATE = 16000
AUDIO_DURATION = 2.0  # seconds, fixed for every clip
SOUND_MIN_CONFIDENCE = 0.45  # below this the game says "Not sure - try again"
SOUND_MIN_CLIPS_PER_CLASS = 6
SOUND_POINTS = 10
