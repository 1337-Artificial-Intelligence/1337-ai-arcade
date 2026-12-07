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

Both runners advance automatically. The ghost controls its own horizontal
velocity and can reverse to intercept a runner. The keyboard or policy
controls vertical movement for the full match.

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
| Automatic horizontal movement | Forward | Forward, matching, braking or reverse |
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

At each physics tick, the ghost estimates when it could reach each active runner's horizontal capture range. The estimate includes current signed velocity, time to brake and accelerate, both entities' boosts, the runner's penalty and their known expiration ticks. It also estimates the time to reach the runner vertically, projecting up to 0.45 seconds of observed vertical motion within the walls. The slower of the two axes determines the estimated interception time. The ghost keeps its previous target if its estimate is within 0.30 seconds of the best candidate. Ties use physical features. Two indistinguishable runners share an intercept until their trajectories diverge.

The ghost requests the target's effective velocity plus a correction for signed horizontal separation. Stopping distance limits the correction far away. Near alignment it decreases in proportion to the gap, allowing the ghost to match a runner while steering vertically. A small overshoot can resolve by braking alone. A runner well behind can draw the ghost into reverse and then back into forward pursuit. The scripted controller steers toward that runner, accounts for passages the runner is about to enter, and considers forward apples when it has steering time to spare.

| Shared pursuit setting | Value |
|---|---:|
| Maximum requested reverse speed, ordinary / boosted | 120 / 162 units/s |
| Horizontal acceleration / braking | 400 / 600 units/s² |
| Position response time | 0.24 s |
| Target-switch margin | 0.30 s |
| World cleanup distance | 300 units |

These are `PhysicsConfig.ghost_reverse_speed`, `ghost_acceleration`, `ghost_braking`, `pursuit_response_seconds`, `pursuit_switch_margin_seconds` and `WorldConfig.cleanup_distance`. Boosts scale both speed limits by 1.35. On expiration, a ghost cruising above the new limit brakes toward it. Each fixed tick moves along one straight swept segment at the new signed velocity. The HUD shows the actual signed speed and pursuit phase. Trails follow that segment, and off-screen arrows point toward the entity's position.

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

### Reverse travel and world retention

Cleanup discards objects whose right edge is more than 300 units behind the rearmost participant's left edge. A reversing ghost can take its left edge back to the trailing runner's left edge minus that buffer, subject to the world origin. A ghost already behind this floor can brake in place or advance. The floor never pushes it forward. Runners advance monotonically, so every past cleanup cutoff stays behind both the runners and the ghost's reachable region.

Generation continues beyond the leading participant using the existing seeded section cursor. A missed apple remains collectible on the way back. A consumed apple is removed once, and the cursor never reissues its section. Live geometry covers the participant spread, one cleanup buffer and the lookahead, plus sections intersecting the edges. Minimum section spacing, speed limits and the configured match duration bound the number of live sections. Widely separated participants require more memory than a tightly grouped chase.

### RL contract

Observation version **3** retains 79 masked `float32` features in `[-1, 1]` and three vertical actions, `MOVE_UP`, `STAY` and `MOVE_DOWN`. A version-2 checkpoint needs a compatible encoder or retraining. Indices below are zero-based and opponent indices are relative to the start of each eight-feature record.

| Feature | Ghost or ghost opponent | Runner or runner opponent |
|---|---|---|
| Own 1 / 2 | Signed velocity for the next swept segment / actual last segment | Next effective forward speed / last velocity |
| Own 5 | Requested signed velocity before acceleration and boundary limits | Remaining penalty |
| Own 6 | Selected physical opponent slot, +1 first, −1 second, 0 shared or absent | Remaining collision cooldown |
| Own 8 | Available reverse distance divided by lookahead, capped at 1 | Alive flag |
| Opponent 3 | Current signed horizontal velocity | Effective forward speed |
| Opponent 6 / 7 | Requested signed velocity / target relative to observer (+1 self, −1 competitor, 0 shared or absent) | Remaining penalty / cooldown |

The velocity scale is the largest configured runner, ghost-forward or ghost-reverse base speed times the maximum multiplier. Opponent records retain relative x/y, vertical velocity and boost time. Comparing current, next and requested velocities distinguishes braking from accelerating in either direction. Ghost apple slots include both sides, nearest horizontally first. Runners retain their forward object view.

Distance shaping uses the change in Euclidean separation for each runner and the change in minimum separation for the ghost. The same set of runners participates at both ends of a decision, including capture. A target switch carries no reward. At the preset speeds a whole decision cannot reach the distance clip, so a closed pursuit loop earns zero net distance reward and still incurs the ghost's time cost. Collected apples pay once. The ghost receives 20 for capture, −0.15 per second and 0.03 per apple. A single pickup can offset 0.2 seconds of delay, but repeated crossings cannot regenerate that pickup. The evaluation gave no reason to change reward weights.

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

### M07.2 results

Both revisions used the same episode seeds and fixed action cadence. The full suite uses eight policy matchups per difficulty, 16 episodes each, seeds 42–57. The solo M07.1 comparison and both throughput runs were repeated from source on the same host. Per-matchup scores, timing, reward components, signed movement and slot outcomes are available in the [M07.2 measurements](docs/m072-evaluation.json) and the [M07.1 archive](docs/m071-evaluation.json).

| Solo scripted runner and ghost | M07.1 captures | M07.2 captures | Mean survival, M07.1 → M07.2 | Mean distance, M07.1 → M07.2 | Minimum distance, M07.1 → M07.2 |
|---|---:|---:|---:|---:|---:|
| Easy | 0/16 (0%) | 0/16 (0%) | 30.0 → 30.0 s | 796.9 → 845.7 | 324.5 → 351.6 |
| Normal | 5/16 (31.25%) | 3/16 (18.75%) | 49.5 → 53.4 s | 594.0 → 613.8 | 34.0 → 34.0 |
| Hard | 14/16 (87.5%) | 13/16 (81.25%) | 39.8 → 43.8 s | 269.8 → 290.9 | 34.0 → 34.0 |

Distances are center-to-center units sampled at decision endpoints. The mean averages over runners and weights by executed ticks. With two scripted runners the M07.2 ghost captured in 1/16, 8/16 and 7/16 matches on Easy, Normal and Hard. The M07.1 counts were 2, 8 and 7.

Across the 384-match suite, individual overtakes fell from 119 to 3 (0.0235 per simulated minute in M07.2). M07.2 recorded 7,661.84 seconds of forward travel, zero seconds of backward travel and zero direction changes. Two of the three overtaken runners crossed back or were captured, averaging 0.136 seconds from overtake to recovery. The third encounter ended without recovery of that runner. Ordinary play in this sample primarily exercised braking and speed matching.

### Controlled recovery

Each preset also ran three short drills at the production decision cadence. The first starts one unit short of passing a penalized runner, vertically separated. The second starts 200 units beyond a missed intercept while moving forward under boost. The competitive drill starts one unit short of the trailing runner, lets the leader collect an apple and holds ghost steering level for the first 1⅓ seconds. The regular scripted ghost then takes over. All nine trials captured the designated runner.

| Difficulty | Live overtake to capture | Deep overshoot to capture / time reversing | Competitive overtake to capture / time reversing |
|---|---:|---:|---:|
| Easy | 1.080 s | 1.251 / 0.734 s | 2.089 / 0.167 s |
| Normal | 1.082 s | 1.339 / 0.772 s | 2.242 / 0.200 s |
| Hard | 1.082 s | 1.399 / 0.799 s | 2.376 / 0.217 s |

The shallow intercept resolved while moving forward. Each deep trial captured during reverse travel. Each competitive trial passed the runner, reversed, resumed forward movement and caught that same runner. The evaluator reads signed velocity and fractional crossing times from `StepEvents.ghost_vx`, `overtakes` and `runners_passing_ghost`. Movement durations include the fraction of the terminal tick actually traveled. A recovery pairs an observed overtake with the same runner crossing back or being captured. The pre-positioned deep drill reports elapsed time from its initial state because the crossing happened before the measurement window.

### Runner slots and throughput

The separate 512-seed check used two random runners, a scripted ghost and seeds 1000–1511. A simultaneous capture counts in both columns. Exchanging both initial positions and policy RNG streams measures whether the outcome follows the physical runner.

| Difficulty | M07.1 slot 0 / 1 | M07.2 slot 0 / 1 | M07.2 with slots exchanged |
|---|---:|---:|---:|
| Easy | 53.9% / 46.5% | 52.1% / 48.4% | 48.6% / 52.0% |
| Normal | 50.4% / 49.8% | 52.1% / 48.2% | 48.2% / 52.1% |
| Hard | 51.6% / 49.0% | 52.5% / 49.0% | 49.2% / 52.3% |

The exchanged rates track the other slot within one capture per 512 episodes. Exact simultaneous apple contacts still use the original seeded tie resolution. These samples measure scripted and random play. They leave human difficulty, learned-policy behavior and small slot effects open.

The single-process throughput benchmark ran 100 Normal matches, two random runners and a random ghost, seeds 42–141, on Linux with CPython 3.12.16 and an Intel Core i7-13800H. Within each revision, raw and wrapped simulations used identical actions and reached the same capture and tick counts.

| Revision | Physics ticks | Captures | Raw ticks/s | Wrapped ticks/s | Simultaneous RL decisions/s |
|---|---:|---:|---:|---:|---:|
| M07.1 | 70,844 | 99 | 10,168 | 5,887 | 1,474 |
| M07.2 | 54,745 | 98 | 7,408 | 4,711 | 1,180 |

The added interception calculation has a measurable cost. The wrapper reuses the current physics plan for each observer. Rates vary with host load and episode length.

### Reproduction

From the project directory with its virtual environment active, run

```bash
python -m pytest -q
python -m src.training.evaluate_balance --suite --difficulty all --episodes 16 --seed 42 --output /tmp/m072-suite.json
python -m src.training.evaluate_balance --controlled --difficulty all --episodes 1 --seed 42 --output /tmp/m072-controlled.json
python -m src.training.evaluate_balance --runner random --ghost scripted --runners 2 --difficulty all --episodes 512 --seed 1000 --output /tmp/m072-slots.json
python -m src.training.evaluate_balance --runner random --ghost scripted --runners 2 --difficulty all --episodes 512 --seed 1000 --swap-slots --output /tmp/m072-exchanged.json
python -m src.training.evaluate_balance --throughput --difficulty normal --runners 2 --episodes 100 --seed 42 --output /tmp/m072-throughput.json
```

For the before measurements, export M07.1 to a temporary directory and use the same interpreter

```bash
project_python="$PWD/.venv/bin/python"
baseline_dir=$(mktemp -d)
git -C ../.. archive c592a100a6b97036116d6153fb65b6d4df8ff221:projects/ghost-chase | tar -x -C "$baseline_dir"
(
  cd "$baseline_dir" || exit 1
  "$project_python" -m src.training.evaluate_balance --runner scripted --ghost scripted --runners 1 --difficulty all --episodes 16 --seed 42 --output /tmp/m071-solo.json
  "$project_python" -m src.training.evaluate_balance --throughput --difficulty normal --runners 2 --episodes 100 --seed 42 --output /tmp/m071-throughput.json
)
```

The full suite passed **735 tests**, including the official Gymnasium checks for runner and ghost learners, three PettingZoo parallel configurations and dummy-SDL rendering. Generation tests still exercise 6,000 seeded sections, 500 forced-fallback sections and 576 swept maximum-speed waypoint crossings. Pursuit tests exercise 30, 60 and 120 Hz. Fixed-frequency runs replay exactly. The timestep affects the discretization of acceleration.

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

M07.2 is implemented and evaluated headlessly.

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
- [x] M07.2 — Bidirectional ghost pursuit and overshoot recovery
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
