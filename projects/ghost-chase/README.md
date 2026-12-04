# Ghost Chase

> You don't have to be faster than the ghost.
> Just faster than the other runner.

Ghost Chase is an interactive survival game developed for
the 1337 AI Arcade by the 1337 AI Club.

The game combines seeded procedural generation, keyboard play, and
a multi-agent reinforcement learning interface.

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

The human controls their character with the keyboard.

The objective is to survive until the match ends or until
the ghost captures the competing AI runner.

Webcam controls are deferred to M06.

### AI Runner

The AI runner follows the same gameplay and physics rules
as the human runner.

Its scripted controller steers through passages and competes for apples.

### Ghost Agent

The scripted ghost predicts interceptions and pursues either runner.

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

### Section generation and reachability

A section consists of one or more rectangles sharing an x coordinate and width. Random partitions can touch either wall or leave floating obstacles. The generator converts each empty gap into a runner-center interval by insetting each edge by the runner radius plus 3 units of clearance. Its midpoint is a steering waypoint. Apples occupy reachable waypoints in distinct passages. On some sections the sampler favors the route farthest from its nearest predecessor.

An edge joins two waypoints if a runner can clear the first rectangle, change height, and enter the second at maximum boosted speed. The horizontal budget excludes the previous width and both runner radii and is capped by visible lookahead. The generator rounds travel time down to whole 4-tick decisions and reserves one decision for alignment. Each interval accommodates the half-step steering error on either side of its waypoint. Every old waypoint has an exit and every new waypoint has an entry. The first section must pass the same test for both the solo and paired spawn arrangements.

Each window contains an adjacent pair with disjoint *physical* collision-free center intervals. This forces a change of height even for a player willing to skim the clearance margin. Before accepting a random section, the generator also certifies its connection to the next deterministic fallback at minimum spacing. After 24 unsuccessful proposals it uses the validated fallback. All decisions use a local seeded RNG, so extending the world in smaller chunks produces the same geometry.

### Pursuit and difficulty

When the ghost passes the leading active runner, it brakes for the next tick. The recovery cap is 65.625 units/s across the presets, below a penalized runner’s 150 units/s. The ghost resumes pursuit when a runner leads by 40 units. Apple timers continue under braking and any remaining boost takes effect on release. The HUD displays the effective speed and recovery status.

| Setting | Easy | Normal (default) | Hard |
|---|---:|---:|---:|
| Runner / ghost base speed (units/s) | 250 / 235 | 250 / 259 | 250 / 273 |
| Initial lead (units) | 350 | 250 | 200 |
| Match duration (s) | 30 | 60 | 90 |
| Section spacing, leading edge to leading edge | 340–500 | 260–380 | 220–300 |
| Minimum raw gap / center interval height | 140 / 102 | 100 / 62 | 80 / 42 |
| Stationary-lane window (sections) | 8 | 6 | 4 |
| Boundary probability per side in random partitions | 0.45 | 0.65 | 0.85 |
| Apple section probability / detour preference | 0.80 / 0.15 | 0.65 / 0.25 | 0.60 / 0.40 |
| Boost duration (s), multiplier 1.35 | 1.25 | 2.5 | 1.15 |

All presets use a 720-unit world, 2–3 passages, 24–44-unit obstacle widths, a 24-unit minimum obstacle height, and up to two apples per section. Boundary probability controls proposals. Reachability and fallback selection affect the observed frequency.

### RL contract

Observation version 2 retains 79 masked float32 features in [-1, 1]. Own slot 5 and opponent-record slot 6 encode the recovery bit for a ghost and remaining penalty duration for a runner. Own slots 1 and 2 distinguish next-tick effective speed from last-tick velocity. Opponent speed includes recovery. Other feature meanings and the three actions (up, stay, down) carry over from M07.

The runner considers the current and following sections, steering distance, apples, and nearby pursuit. The ghost compares predicted runner positions using relative effective speed and can intercept a runner or divert for a boost. Both operate on structured simulation observations and keep no episode memory.

Distance shaping uses the change in Euclidean separation. Closing a gap from ahead also rewards the ghost. During Hard tuning the ghost collected 11.8 apples per simulated minute versus a time cost of 9 reward units/minute. Reducing its apple reward from 1 to 0.03 keeps even the long-run section supply bound below the time cost across presets. Capture, timeout, contested collection, and truncation use the existing event and result rules.

## Winning Conditions

The human wins if:

- The ghost captures the AI runner first.
- The survival timer expires before either runner is captured.

The human loses if the ghost captures them first.

Simultaneous capture of both runners results in a draw.

## Artificial Intelligence

The planned training pipeline uses two opposing reinforcement learning policies.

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

## Headless balance evaluation

From the project directory, activate the virtual environment and run:

```bash
python -m src.training.evaluate_balance --suite --difficulty all --episodes 16 --seed 42 --output /tmp/balance.json
python -m src.training.evaluate_balance --difficulty all --runner random --ghost scripted --runners 2 --episodes 512 --seed 1000 --output /tmp/slots.json
python -m src.training.evaluate_balance --throughput --difficulty normal --runners 2 --episodes 100 --seed 42
```

The suite compares eight matchups using the parallel RL wrapper and the same sixteen episode seeds per matchup and difficulty. Single-matchup runs accept `--runner` and `--ghost` with `stay`, `up`, `down`, `random`, or `scripted`. The utility prints JSON by default. The full M07 and M07.1 measurements include slot outcomes, sampled distances, speeds, recovery, all reward components, and throughput. [Recorded evaluation](docs/m071-evaluation.json)

| Difficulty | Runners | Ghost | Captures out of 16, M07 → M07.1 | Final survival, mean / median (s) | Runner 0 hits / apples per minute |
|---|---|---|---:|---:|---:|
| Easy | 1 × stay | scripted | 9 → 16 | 5.4 / 4.8 | 22.0 / 0.0 |
| Easy | 1 × up | scripted | 0 → 16 | 5.4 / 4.9 | 22.9 / 0.0 |
| Easy | 1 × down | scripted | 0 → 16 | 5.7 / 4.9 | 22.5 / 0.0 |
| Easy | 1 × random | scripted | 3 → 16 | 8.1 / 6.9 | 18.6 / 4.2 |
| Easy | 1 × scripted | scripted | 0 → 0 | 30.0 / 30.0 | 0.0 / 24.0 |
| Easy | 2 × random | scripted | 5 → 16 | 5.6 / 5.1 | 22.1 / 1.3 |
| Easy | 2 × scripted | scripted | 0 → 2 | 27.9 / 30.0 | 0.0 / 17.9 |
| Easy | 1 × scripted | random | 0 → 0 | 30.0 / 30.0 | 0.0 / 24.0 |
| Normal | 1 × stay | scripted | 10 → 16 | 3.6 / 3.2 | 23.1 / 0.0 |
| Normal | 1 × up | scripted | 0 → 16 | 3.6 / 3.4 | 24.2 / 0.0 |
| Normal | 1 × down | scripted | 0 → 16 | 3.7 / 3.6 | 24.6 / 0.0 |
| Normal | 1 × random | scripted | 16 → 16 | 4.1 / 3.9 | 20.2 / 2.8 |
| Normal | 1 × scripted | scripted | 0 → 5 | 49.5 / 60.0 | 0.0 / 29.0 |
| Normal | 2 × random | scripted | 16 → 16 | 4.1 / 3.9 | 24.1 / 0.9 |
| Normal | 2 × scripted | scripted | 0 → 8 | 39.6 / 52.2 | 0.0 / 25.0 |
| Normal | 1 × scripted | random | 0 → 0 | 60.0 / 60.0 | 0.0 / 28.4 |
| Hard | 1 × stay | scripted | 11 → 16 | 3.0 / 3.0 | 21.0 / 0.0 |
| Hard | 1 × up | scripted | 0 → 16 | 3.1 / 3.0 | 22.9 / 0.0 |
| Hard | 1 × down | scripted | 3 → 16 | 3.0 / 3.0 | 21.3 / 0.0 |
| Hard | 1 × random | scripted | 16 → 16 | 3.3 / 3.0 | 20.6 / 2.3 |
| Hard | 1 × scripted | scripted | 0 → 14 | 39.8 / 35.6 | 0.0 / 28.6 |
| Hard | 2 × random | scripted | 16 → 16 | 3.2 / 3.0 | 23.7 / 1.2 |
| Hard | 2 × scripted | scripted | 0 → 7 | 54.0 / 90.0 | 0.0 / 29.8 |
| Hard | 1 × scripted | random | 0 → 3 | 77.8 / 90.0 | 0.0 / 29.1 |

Both boundary policies hit obstacles on every difficulty in aggregate. The scripted solo runner recorded zero penalties across all 48 matches and collected 24–29 apples/minute. Hard produced 14 captures with the scripted ghost and three with a random ghost. Across all 384 final matches, ghosts overtook individual runners 119 times and entered recovery 94 times, spending 20.6 simulated seconds braking.

In the independent 512-seed random-competitive check, per-slot capture percentages were 53.9 / 46.5 on Easy, 50.4 / 49.8 on Normal and 51.6 / 49.0 on Hard. A draw counts toward both slots. These measurements leave uncertainty about small slot effects. Competitive scripted captures also vary with resource competition: Normal had eight and Hard had seven in the sixteen-seed sample.

### Throughput and verification

On an Intel Core i7-13800H with CPython 3.12.16 under Linux, 100 headless Normal matches used two random runners and a random ghost, seeds 42–141. The raw simulator and parallel wrapper consumed identical actions and reached identical tick counts within each revision.

| Revision | Total ticks | Captures / timeouts | Raw ticks/s | Wrapped ticks/s | Simultaneous RL decisions/s |
|---|---:|---:|---:|---:|---:|
| M07 | 202,768 | 59 / 41 | 14,086 | 9,971 | 2,494 |
| M07.1 | 70,844 | 99 / 1 | 23,696 | 13,713 | 3,434 |

The earlier reported benchmarks were 3,537 raw ticks/s and 2,843 wrapped ticks/s (711 decisions/s). The same-host comparison above controls seeds, policies and entry points. Episode lengths and obstacle densities changed. Profiling two Hard scripted competitive matches before optimization found 1.24 million swept circle–rectangle calls. The simulation now checks horizontal bounds before running precise swept contact tests.

Run `python -m pytest -q` for the full suite. M07.1 passed 703 tests, including the Gymnasium checker, three PettingZoo parallel checker configurations, and dummy-SDL keyboard and rendering tests. Generation checks cover 6,000 sections across 30 difficulty/seed combinations plus 500 forced-fallback sections. Separate trajectory tests drove 576 section crossings at maximum speed from solo and paired spawn heights, checking swept contacts and collectible waypoints.

The section graph certifies center-to-center routes. Its conservative edges can exclude maneuvers a skilled player could execute near a corner. The recurring disjoint pair and fallback waypoints provide structure a learned policy might recognize. The fixed six obstacle slots can truncate the *following* section. Dense runner apple rewards, long-horizon credit assignment, and human accessibility still need evaluation with learned policies and keyboard players.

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

M07.1 is implemented and evaluated headlessly.

- [x] Project directory structure
- [x] M00 — Project initialization and verification
- [x] M01 — Configuration and entities
- [x] M02 — Physics engine
- [x] M03 — Procedural world generation
- [x] M04 — Core simulation
- [x] M05 — Graphics and keyboard gameplay
- [ ] M06 — Computer vision controls (deferred)
- [x] M07 — Multi-agent RL interface
- [x] M07.1 — Environment complexity and gameplay balancing
- [ ] M08 — DQN infrastructure (pending)
- [ ] M09 — Runner training
- [ ] M10 — Ghost training
- [ ] M11 — Adversarial training
- [ ] M12 — Competitive training
- [ ] M13 — Final game modes
- [ ] M14 — Evaluation and balancing
- [ ] M15 — Club Fair release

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
