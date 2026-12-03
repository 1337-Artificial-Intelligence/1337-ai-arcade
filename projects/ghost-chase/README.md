# Ghost Chase

> You don't have to be faster than the ghost.
> Just faster than the other runner.

Ghost Chase is an interactive survival game developed for
the 1337 AI Arcade by the 1337 AI Club.

The project combines multi-agent reinforcement learning,
adversarial learning, procedural environment generation,
and real-time computer vision.

Participants compete against an AI-controlled runner while
both attempt to escape an AI-controlled ghost.

## Gameplay

The game takes place in a horizontally scrolling environment
containing obstacles, multiple passages, and collectible
speed boosts.

All characters automatically move forward. Their vertical
movement is controlled by either a human or an AI policy.

## Graphical Gameplay

Launch Ghost Chase:

```bash
python -m src.main --play
```

Launch with a specific difficulty and seed:

```bash
python -m src.main --play --difficulty hard --seed 1337
```

### Available Modes

- Competitive Chase: Human runner versus a scripted runner,
  with both pursued by a scripted ghost.
- Solo Survival: Human runner versus a scripted ghost.

### Controls

| Key | Action |
|---|---|
| W / Up Arrow | Move upward |
| S / Down Arrow | Move downward |
| P | Pause or resume |
| R | Restart paused or completed match |
| ESC | Return to menu |
| Enter | Start or replay match |

The current gameplay implementation uses scripted opponents.
Trained reinforcement learning policies and webcam-based
head tracking will be introduced in later milestones.

### Human Runner

The human controls their character using head movements
detected through a webcam.

The objective is to survive until the match ends or until
the ghost captures the competing AI runner.

Keyboard controls will also be supported.

### AI Runner

The AI runner follows the same gameplay and physics rules
as the human runner.

It learns to navigate obstacles, collect speed boosts,
and escape the ghost using reinforcement learning.

### Ghost Agent

The ghost learns to pursue and capture either runner.

Unlike the runners, the ghost can pass through obstacles
without receiving movement penalties.

It can also collect apples to temporarily increase its
movement speed.

## Game Mechanics

| Mechanic | Runner | Ghost |
|---|---|---|
| Automatic forward movement | Yes | Yes |
| Vertical movement | Controlled | Controlled |
| Obstacle collision | Speed penalty | Ignored |
| Apple collection | Speed boost | Speed boost |
| Objective | Survive | Capture |

Apples are shared resources and disappear after collection.

Speed boosts and penalties are temporary and cannot stack
indefinitely.

Obstacle sections provide multiple possible routes.

## Winning Conditions

The human wins if:

- The ghost captures the AI runner first.
- The survival timer expires before either runner is captured.

The human loses if the ghost captures them first.

Simultaneous capture of both runners results in a draw.

## Artificial Intelligence

Ghost Chase uses two opposing reinforcement learning policies.

### Runner Policy

The runner learns to:

- Avoid obstacles.
- Collect useful speed boosts.
- Select efficient routes.
- Maintain distance from the ghost.
- Survive longer than competing runners.

### Ghost Policy

The ghost learns to:

- Pursue vulnerable runners.
- Reduce distance to its targets.
- Collect speed boosts.
- Select and switch between potential targets.
- Capture a runner before the survival timer expires.

The planned learning algorithm is Deep Q-Learning (DQN).

The two agent types share learning infrastructure but maintain
independent neural network weights and training configurations.

### Training Strategy

1. Independent runner training.
2. Independent ghost training against scripted opponents.
3. Training against pretrained opposing policies.
4. Alternating adversarial training with frozen opponents.
5. Competitive training with two runners and one ghost.
6. Evaluation and deployment of selected checkpoints.

## Planned Game Modes

| Mode | Description |
|---|---|
| Human vs AI | Human and AI runner compete while escaping the ghost |
| Solo Survival | Human runner attempts to survive against the ghost |
| AI Spectator | Observe AI-controlled runners and ghost |
| Training | Headless reinforcement learning execution |

## Technology Stack

- Python 3.12
- Pygame
- NumPy
- PyTorch
- Gymnasium
- PettingZoo
- OpenCV
- MediaPipe
- TensorBoard
- Pytest

## Project Structure

```text
ghost-chase/
├── assets/
│   ├── fonts/
│   ├── sounds/
│   └── sprites/
├── models/
│   ├── ghost/
│   └── runner/
├── src/
│   ├── agents/
│   ├── computer_vision/
│   ├── environment/
│   ├── game_modes/
│   ├── graphics_engine/
│   ├── training/
│   ├── config.py
│   ├── runtime.py
│   └── main.py
├── tests/
├── requirements.txt
├── pytest.ini
└── README.md
```

## Architecture

The simulation environment is independent of rendering,
computer vision, and reinforcement learning libraries.

The same simulation is used during human gameplay,
AI gameplay, and headless training.

Rendering must never modify simulation state.

Human and AI runners follow identical gameplay rules.

## Installation

Python 3.12 is recommended.

From the Ghost Chase project directory:

```bash
python3.12 -m venv .venv
```

Activate the virtual environment.

Bash:

```bash
source .venv/bin/activate
```

Fish:

```fish
source .venv/bin/activate.fish
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

### PyTorch Installation

For NVIDIA GPUs with a compatible driver:

```bash
python -m pip install torch==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128
```

For CPU-only execution:

```bash
python -m pip install torch==2.8.0 \
    --index-url https://download.pytorch.org/whl/cpu
```

Choose only one PyTorch distribution.

Install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The requirements file pins direct dependencies.
A complete environment snapshot should be generated after
successful installation for reproducible deployment.

## Execution

Run the application from the project root:

```bash
python -m src.main
```

Display available arguments:

```bash
python -m src.main --help
```

Force CPU execution:

```bash
python -m src.main --device cpu
```

Force CUDA execution:

```bash
python -m src.main --device cuda
```

Configure the random seed:

```bash
python -m src.main --seed 1337
```

Enable debug logging:

```bash
python -m src.main --log-level DEBUG
```

## Testing

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

Run tests without hardware-dependent or slow tests:

```bash
python -m pytest -m "not gpu and not camera and not slow"
```

## Models and Assets

Selected pretrained model checkpoints will be stored under:

- `models/runner/`
- `models/ghost/`

Temporary checkpoints, training logs, and experimental
results must not be committed.

Large model files should be distributed through an
appropriate release or artifact storage mechanism.

Downloaded computer vision models must have documented
sources, licenses, versions, and installation instructions.

All assets included in the repository must be original or
properly licensed.

## Privacy

Webcam input will be processed locally.

The application must not record, store, or transmit
participant camera footage.

## Development Status

The project is currently in its initialization milestone.

- [x] Project directory structure
- [ ] M00 — Project initialization and verification
- [ ] M01 — Configuration and entities
- [ ] M02 — Physics engine
- [ ] M03 — Procedural world generation
- [ ] M04 — Core simulation
- [ ] M05 — Graphics and keyboard gameplay
- [ ] M06 — Computer vision controls
- [ ] M07 — Multi-agent RL interface
- [ ] M08 — DQN infrastructure
- [ ] M09 — Runner training
- [ ] M10 — Ghost training
- [ ] M11 — Adversarial training
- [ ] M12 — Competitive training
- [ ] M13 — Final game modes
- [ ] M14 — Evaluation and balancing
- [ ] M15 — Club Fair release

Gameplay, graphical interfaces, computer vision, and
reinforcement learning are not implemented yet.

## Contributing

Follow the contribution guidelines defined in the
1337 AI Arcade root README.

All project-specific implementations must remain within
the Ghost Chase project directory.

## License

This project follows the licensing terms of the
[1337 AI Arcade repository](../../LICENSE).

Third-party dependencies, assets, and pretrained models
remain subject to their respective licenses.
