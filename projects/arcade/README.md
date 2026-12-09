# AI Arcade

A desktop arcade written in **Python + Pygame** with three games, each using a different
kind of "AI":

| Game | Input | What the AI is |
|------|-------|----------------|
| **Rock Paper Scissors** | webcam | MediaPipe hand landmarks (pre-trained model) + a transparent rule-based gesture classifier |
| **AI Pong** | keyboard | A *prediction algorithm* (no machine learning): it computes where the ball will arrive, including wall bounces |
| **Guess the Animal Sound** | microphone | MFCC features + a scikit-learn classifier **you train** on human animal imitations |

Everything runs locally. No internet is needed while playing.

## Requirements

* Linux (developed for Ubuntu/Debian laptops); macOS/Windows should work too but are untested.
* **[uv](https://docs.astral.sh/uv/)** for packaging (install: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  or `pipx install uv`). uv can also download a suitable Python for you.
* **Python 3.10 - 3.12** (MediaPipe 0.10.21 has no wheels for 3.13+; set in `pyproject.toml`).
* A webcam (Rock Paper Scissors) and a microphone (Guess the Sound). Both games have a
  keyboard **demo mode** if the device is missing.
* System package for the microphone: `sudo apt install libportaudio2`


## Install and run

```bash
uv sync                  # creates .venv and installs the locked dependencies (uv.lock)
uv run python -m src.main   # launches AI Arcade
```

The Makefile wraps these: `make install` = `uv sync`, `make run` = `uv run python -m src.main`.
(`uv run` also syncs automatically, so `make run` alone is enough the first time.)

Other commands:

```bash
make test           # automated tests (uv run pytest)
make smoke          # headless check that every screen opens
make collect-audio SPEAKER=youssef COUNT=10   # record animal imitations
make train-audio                              # train + evaluate the classifier (ALGO=svm for an SVM)
make clean
```

Options: `uv run python -m src.main --fullscreen`. The window is 1280x720 and scales to fit smaller screens.

## Controls

**Everywhere:** `Ctrl+Q` quits the app, closing the window quits, `Esc` goes back to the menu.

**Menu:** Up/Down + Enter, mouse, or `1` / `2` / `3`.

**Rock Paper Scissors**
* Show one hand to the camera. `Space` starts a round: a 3-2-1 countdown, then on SHOOT the game samples your gesture for ~0.8 s and uses the stable majority.
* `X` reset score, `L` show/hide hand landmarks, `D` demo mode.
* Demo mode (automatic when no camera works): `1` rock, `2` paper, `3` scissors.
* "No hand detected" or an unclear/unstable gesture **never counts as a round**; a held gesture scores once per round.

**AI Pong**
* `W`/`S` or `Up`/`Down` move your (left) paddle. `1`/`2`/`3` or Left/Right pick the difficulty. `Space`/`Enter` start/restart, `Esc` pause menu, `T` shows the AI's current target. First to 7 wins.

**Guess the Animal Sound**
* A target animal is shown. Press `Space`, imitate it for 2 seconds, and the game shows its guess, the confidence per animal and awards 10 points for a confident correct guess.
* Low confidence says "Not sure - try again" and does not count as a round. `N` next animal, `D` demo mode (keyboard `1-4` "answers", **no audio and no AI**, clearly labelled).

## The Sound game needs a trained model (one-time setup)

There is deliberately **no pre-trained model and no fake dataset**: human imitations of animals
are very different from real animal recordings, so the model must learn from imitations.

1. `make collect-audio SPEAKER=yourname COUNT=10` - records 10 two-second clips per animal
   (cat, dog, cow, duck) into `data/sound_dataset/<animal>/`. Vary your imitations. Ask friends
   to run it with their own `SPEAKER=name` - more speakers makes a much better model.
2. `make train-audio` - extracts features, trains, evaluates on held-out clips and saves
   `models/sound_classifier.joblib` (+ a JSON report). Needs at least 6 clips per animal.
3. `make run` -> Guess the Sound.

You can also copy your own `.wav` files into `data/sound_dataset/<animal>/`, named
`<speaker>_<anything>.wav`. Add more animals by creating another folder (labels come from the
folder names; the game uses whatever labels the model was trained on).

### How the audio classifier works
`recorder.py` (sounddevice, 16 kHz mono, 2 s, in a worker thread) -> `audio_features.py`
(remove DC offset, trim silence, pad to fixed length, normalise, 40-band log-mel, 20 MFCCs;
mean/std/delta-std over *active* frames + spectral centroid, zero-crossing rate, energy and how
long the sound lasts = 67 numbers) -> `sound_classifier.py` (StandardScaler + Random Forest by
default, or a calibrated SVM with `ALGO=svm`) -> label + probability. MFCCs are computed with
numpy/scipy (no librosa/numba needed).

Quality checks before any prediction: silence / too quiet, clipping/too loud, too short.

### Honest limitations
* Recognising *human imitations* of animals is hard. With a small dataset this is a **prototype**.
* Accuracy printed by `make train-audio` is measured on clips the model did not train on, but
  clips from the same speaker are similar. When 2+ speakers exist the report also prints a
  **leave-one-speaker-out** accuracy - trust that number more.
* Confidence is the model's probability, not a guarantee. Below 45% the game says "Not sure".
* Noisy rooms, cheap microphones and unusual voices reduce accuracy.

## How Rock Paper Scissors recognition works

```
Webcam -> OpenCV frame (worker thread) -> mirror -> MediaPipe Hands (21 landmarks)
       -> gesture_recognizer (rules) -> RoundManager (countdown, stable capture)
       -> computer move (uniform random) -> winner -> Pygame display
```
* The preview is **mirrored** (like a mirror) because it feels natural; gestures are not
  left/right sensitive.
* MediaPipe only finds landmarks. `gesture_recognizer.py` decides the gesture with simple
  geometry: for each finger, `ratio = |tip - wrist| / |knuckle - wrist|`; a ratio above 1.35
  means "extended". No fingers extended = rock, all four = paper, index+middle only = scissors,
  anything else = ambiguous (no guess is made). Ratios are relative to the same hand, so it does
  not depend on position, hand size or rotation. This is a **rule**, not a trained model - chosen
  because it is transparent and reliable.
* The computer's move is picked only after your gesture is locked in, uniformly at random.
* The camera runs in its own thread; Pygame only reads the latest result, so rendering never
  blocks. The camera is released when you leave the screen or quit.

## How the Pong AI works

`src/games/pong/ai_opponent.py` - a plain algorithm:
1. Read ball position and velocity.
2. If the ball is coming toward the AI: `t = (paddle_x - ball_x) / ball_vx`.
3. Predicted `y = ball_y + ball_vy * t`, then "unfold" the wall bounces by folding `y` into the
   playable height (a triangle wave).
4. Move the paddle toward that `y` with a **limited speed** (it never teleports).

Difficulty changes parameters only: max paddle speed (330 / 470 / 610 px/s, always below the
player's 680), reaction time (how often it re-plans: 0.45 / 0.25 / 0.10 s) and aim error
(75 / 35 / 12 px). Physics use delta time with sub-stepping, so ball speed does not depend on
frame rate and the ball cannot tunnel through a paddle or get stuck inside one. The bounce angle
depends on where the ball hits the paddle, and the ball speeds up slightly with each hit.

## Project structure

```
ai_arcade/
├── Makefile  pyproject.toml  uv.lock  README.md  .gitignore
├── assets/{images,sounds,fonts}/   optional: icon.png, any .ttf font (see assets/README.md)
├── data/sound_dataset/{cat,dog,cow,duck}/   your .wav recordings
├── models/                         trained model is saved here
├── scripts/download_hand_model.py  only needed with mediapipe >= 0.10.22
├── src/
│   ├── main.py  app.py  config.py  # entry point, loop, constants
│   ├── core/scene_manager.py       # one loop, scenes switch safely, cleanup on exit
│   ├── ui/{menu,widgets}.py
│   ├── utils/{asset_loader,sfx,audio_io}.py
│   └── games/
│       ├── rps/   rules, gesture_recognizer, round_manager, hand_tracker, game
│       ├── pong/  entities (physics), ai_opponent, game
│       └── sound_guess/  audio_features, sound_classifier, recorder, collect_data, train, game
└── tests/
```
Deviations from the brief: RPS rules live in `rps/rules.py` and round logic in
`rps/round_manager.py` (so they are testable without Pygame); Pong physics are in
`pong/entities.py`; the audio game gained `collect_data.py` and `train.py`; there is no
`librosa` dependency; packaging is uv (`pyproject.toml` + `uv.lock`, `package = false` because it is an app).

## Troubleshooting

* **"Camera unavailable"** - check no other app uses the camera; on Linux make sure your user can
  read `/dev/video0` (`ls -l /dev/video0`, `groups`; add yourself to the `video` group). Try
  `CAMERA_INDEX = 1` in `src/config.py`. Demo mode still works.
* **"Hand tracking unavailable ... model file missing"** - you have mediapipe >= 0.10.22.
  Either keep the pinned version (`uv sync` restores `mediapipe<0.10.22` from the lockfile) or run `make hand-model`.
* **Microphone: "PortAudio library not found"** - `sudo apt install libportaudio2`, then restart.
* **"No microphone found"** - plug one in / check system sound settings.
* **Sound game says "Setup needed"** - follow the 3 steps in "one-time setup" above.
* **uv cannot resolve/install mediapipe** - you need Python 3.10-3.12. Run `uv python install 3.12` and then `uv sync`.
* **`uv: command not found`** - install uv (see Requirements) and open a new terminal.
* **Black window / no fast renderer** (headless or remote sessions) - needs a desktop session.
* **ModuleNotFoundError: src** - run from the project folder: `uv run python -m src.main`.

## Testing status

Automated (`make test`, 60 tests): all 9 RPS combinations, gesture rules on synthetic hands
(rotated/scaled/shifted), one-score-per-held-gesture, no-hand/uncertain rounds, Pong
walls/paddles/scoring/win/tunnelling/frame-rate independence, AI intercept maths and difficulty
ordering, audio preprocessing on silence/short/long/NaN clips, quality checks, dataset ->
train -> save -> load -> predict on a synthetic dataset, and menu -> game -> menu navigation,
camera release on exit, and a broken scene falling back to the menu.

Not tested in the build environment (no webcam, microphone or display): real webcam gesture
accuracy, real microphone recording, real-voice classifier accuracy, audible sound effects.
Please try these on your laptop: play RPS with rock,
paper and scissors a few times in your normal lighting; record the dataset; train; play.
