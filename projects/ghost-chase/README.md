# Ghost Chase

> You don't have to be faster than the ghost.
> Just faster than the other runner.

Ghost Chase is an arcade escape game developed for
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

## Club fair release

From the Ghost Chase directory, activate the existing environment and launch the demonstration pair.

```bash
source .ghost/bin/activate
make play
```

Press Enter to play **Human vs AI** on **Hard**. Up/Down chooses a mode, Left/Right chooses difficulty, and Tab cycles **Quick Escape** (60 seconds), **Standard Escape** (120 seconds) and **Endurance Escape** (180 seconds, initially selected). The three-second start countdown precedes the challenge. W/S or Up/Down steers, P pauses, R restarts and Esc ends the match.

Both runners advance automatically. Ten seconds before unlock the course ends at a green gate. A locked gate holds your horizontal position while you steer into the opening. At 00:00, enter the aperture to win. The ghost can capture you at the gate. Its capture of your competitor gives you an early win. Simultaneous captures draw. An escaped competitor leaves the field and your match continues. Missing the open-gate deadline loses the match. Both runners share the eight-second escape window and any extension needed for the trailing runner. The HUD shows the actual window. Results and optional JSONL playtest logs distinguish these events.

```bash
make spectate
python -m src.main --play --mode solo
python -m src.main --play --difficulty hard --duration 180 \
  --runner-weights models/release/runner.pt --ghost-weights models/release/ghost.pt
python -m src.main --play --playtest-log runs/human-playtests.jsonl
```

Spectator starts automatically with two frozen runners and a frozen ghost. Gameplay uses greedy inference on CPU by default. An explicitly selected `--scripted` demo appears as such in the menu and HUD. Loading an invalid or missing policy reports the error. Use the local playtest log with human participants to measure difficulty. Count competitive wins, losses, draws and aborts separately.

For another machine, unpack [the distributable ZIP](models/release/ghost-chase.zip), install its `requirements-play.txt` in a Python 3.12 environment and run `python -m src.main --play` from the extracted directory. The archive includes the game source, resolved configuration, two inference policies, manifest and summary. See the [M15.1 escape engineering report](docs/escape-report.md), [original M15 training results](docs/club-fair-report.md) and [release manifest](models/release/manifest.json) for measured performance and limitations.

The event package uses the migrated M15 runner and a ghost with brief G4 updates. In held-out Hard mirror matches the median duration was 16.89, 16.92 and 19.69 seconds for the 60-, 120- and 180-second challenges. The learned runner recorded zero escapes on this panel. The scripted runner escaped in all three solo Endurance matches against the release ghost. The build passed 896 tests and the release runs on CPU; human difficulty still needs local playtesting.

## Production training and release operations

Run these commands in order to train a **new** event pair. With the club fair profile the total configured budget is 1,200,000 transitions. The packaged demonstration is ready to play immediately.

```bash
source .ghost/bin/activate
export CONFIG=configs/club-fair.toml OUTPUT_DIR=runs/escape-production
make train-runner RUNNER_WEIGHTS=models/release-survival-m15/runner.pt
make train-ghost GHOST_WEIGHTS=models/release-survival-m15/ghost.pt
make train-adversarial
make train-competitive
make evaluate
make release
make play DURATION=60
make play DURATION=120
make play DURATION=180
make spectate
# In a second terminal, with the same environment activated
make tensorboard OUTPUT_DIR=runs/escape-production
```

Alternatively run `make train-all OUTPUT_DIR=runs/my-next-event RUNNER_WEIGHTS=models/release/runner.pt GHOST_WEIGHTS=models/release/ghost.pt` in a fresh directory. It runs runner, ghost, adversarial, competitive, evaluate and release in sequence. With the same `OUTPUT_DIR`, `make play` and `make spectate` use that run's release when available. Set `PLAY_DIR=models/release` to choose the packaged pair. `make help`, `make setup`, `make test`, `make smoke`, `make benchmark` and `make tensorboard OUTPUT_DIR=runs/escape-production` are also available. Setup reuses `.ghost`.

### Profiles, budgets and configuration

| Profile | Independent runner / ghost | Adversarial | Competitive | Progression |
|---|---:|---:|---:|---|
| `configs/club-fair.toml` | 200k / 200k | 2 rounds × 100k per side | 2 rounds × 100k per side | Budget |
| `configs/smoke-test.toml` | 16 / 32 | 1 × 16 per side | 1 × 16 per side | Budget, all three durations, mastery assessment disabled |
| `configs/extended.toml` | 800k / 800k | 8 × 100k per side | 8 × 100k per side | Strict, 24 validation maps |
| `configs/bounded-demo.toml` | 12k / 16k | 1 × 6k per side | 1 × 6k per side | Budget, full Hard match |
| `configs/navigation-demo.toml` | 24k runner | — | — | Optional Hard runner experiment with expert action labels |

The club fair configuration uses Hard physics, procedural geometry, 180 seconds, 60 simulation ticks/s and 15 decisions/s. Each runner receives the same physics and a shuffled spawn. The world extends until the final approach seals the generated frontier. Height, spacing, passage sizes, lookahead and cleanup distances are configurable. The ghost observes physical runner features ordered by distance. Human identity stays outside the simulation. MatchSession, Gymnasium, PettingZoo and evaluation share the same simulation, observation v5 and event rewards.

| TOML table | Controls |
|---|---|
| `environment` | Difficulty, match duration, countdown, simulation and decision Hz, spawn separation and initial gap |
| `escape` | Enabled flag, preview and minimum grace in seconds, portal width and height, clear approach length |
| `effects` | Particles, speed trails, proximity warning and distance, screen shake, countdown banner, audio |
| `physics` | Runner/ghost forward and vertical speeds, ghost reverse/acceleration/braking, pursuit switch margin, apple boost and obstacle slowdown |
| `world` | Height, section spacing, obstacle widths, passage sizes, apple probability and generation settings |
| `rewards` | Escape reward, window failure, ghost failure, optional exit progress, legacy timeout, capture, draw, apple, obstacle and distance shaping |
| `runner`, `ghost` | Independent DQN architecture, learning rate, gamma, replay, batch, epsilon, sync, optimization, gradient clip and Double DQN |
| `training` | Steps, rounds, episode cap, validation/maps, checkpoint/log intervals, thresholds, device, threads, seed, scripted/historical mixtures, pool size, replay, exploration and optimizer policy |

**Duration and exit settings.** With `training.sample_durations=true`, each training episode draws once from `training.durations` using `training.duration_weights`. The event defaults are 25% Quick, 25% Standard and 50% Endurance. Evaluation uses the same maps across all configured durations and reports each duration separately. Set `DURATION=120` on a training, evaluation or play target for a fixed challenge. The equivalent CLI flag is `--duration 120`. Training budgets count decisions. Per-block reports include the sampled durations and count of gate-practice starts.

```bash
make train-runner OUTPUT_DIR=runs/escape-fixed DURATION=180 STEPS=300000 RUNNER_WEIGHTS=models/release/runner.pt
make train-runner OUTPUT_DIR=runs/escape-mix RUNNER_WEIGHTS=models/release/runner.pt \
  EXTRA='--set training.durations=[60,120,180] --set training.duration_weights=[0.4,0.3,0.3] --set runner.gamma=0.995'
make train-all OUTPUT_DIR=runs/escape-long-window RUNNER_WEIGHTS=models/release/runner.pt GHOST_WEIGHTS=models/release/ghost.pt \
  EXTRA='--set escape.grace_seconds=12 --set rewards.runner_escape_reward=25'
make play EXTRA='--set effects.sound=false --set effects.proximity_warning=false --set effects.screen_shake=false --set effects.speed_trails=false --set effects.particles=false --set effects.final_countdown=false'
make play EXTRA='--playtest-log runs/human-escape-playtests.jsonl'
```

The club profile uses gamma 0.995 for the runner following the M15 comparison and 0.99 for the ghost. Ten percent of independent runner/ghost training episodes start in the clear approach just before unlock to expose the door objective. Adjust `training.gate_practice_probability` or set it to zero for ordinary starts throughout. Adversarial, competitive, validation and held-out matches always start at the original spawn.

**Model compatibility.** Schema v5 appends eleven features to v4. Supplying a v4 runner or ghost with its role's weights flag migrates the first layer to 102 inputs with zero new columns, resets Adam and replay, and synchronizes the target. New v5 resumable checkpoints restore the entire training state at supported episode/round boundaries. The v4 fallback is the [original M15 ZIP](models/release-survival-m15/ghost-chase.zip). Extract it into a separate directory and run `python -m src.main --play` there with the activated environment. The extracted archive restores the matching original code, policies and configuration. For a v5 comparison using the original survival objective select `CONFIG=configs/survival-only.toml`.

Named CLI flags take precedence over `--set`, then TOML, then the built-in event and difficulty defaults. Unknown keys, invalid types, incompatible geometry and invalid probability ranges produce errors. See every setting and its resolved value with `--dry-run`. Significant physics, reward or timing edits change the distribution the policies encounter. The optional navigation profile sets `training.imitation_epochs` and `training.teacher_probability` to train on scripted vertical-action labels from Hard rollouts alongside DQN updates. The standard profiles use zero imitation epochs. The ordinary Easy and Normal presets remain available to the simulation and legacy curriculum.

```bash
python -m src.training.pipeline --help
python -m src.training.pipeline --phase all --config configs/club-fair.toml --dry-run
python -m src.training.pipeline --phase runner --config configs/club-fair.toml \
  --runner-weights models/runner/stages/R4/best.pt --output-dir runs/gamma-test \
  --device cpu --threads 4 --seed 42 --max-steps 200000 --set runner.gamma=0.995
make train-ghost OUTPUT_DIR=runs/ghost-test STEPS=200000 THREADS=4 DEVICE=cpu \
  RUNNER_WEIGHTS=models/release/runner.pt EXTRA='--set training.ghost_curriculum=false'
make train-adversarial OUTPUT_DIR=runs/league ROUNDS=3 STEPS=100000 \
  RUNNER_WEIGHTS=models/release/runner.pt GHOST_WEIGHTS=models/release/ghost.pt
python -m src.training.pipeline --phase competitive --output-dir runs/league --rounds 2 \
  --set training.competitive_runner_steps=100000 --set training.competitive_ghost_steps=60000 \
  --set 'training.runner_opponents=["models/runner/stages/R4/best.pt","models/release/runner.pt"]'
```

Each training phase accepts `--phase`, `--config`, `--device {auto,cpu,cuda}`, `--threads`, `--seed`, `--max-steps`, `--episodes`, `--resume`, `--runner-weights`, `--ghost-weights`, `--output-dir`, `--progression {strict,budget}`, `--dry-run` and repeated `--set group.field=value`. Alternating phases accept `--rounds`. For alternating training, `--max-steps` sets **each learner's budget in each round**. Independent ghost stages divide the overall ghost budget. `--episodes` caps episodes for the entire training phase. In evaluation/release it sets the number of maps per panel. Each competitive map runs with both policy-to-slot assignments.

### Learning, opponents and checkpoint handoff

The runner initializes from paired full-strength Hard validation of compatible M09 policies under `models/runner` unless a specific checkpoint is supplied. Selection maximizes win rate, then duration, then fewer penalties and more apples. The bundled runner supplies initialization on installs without the legacy directory. `training.pursuit_strengths=[0.5,0.75,1.0]` samples scripted vertical steering strength per training episode. Validation always uses full pursuit. Physics and geometry use the selected event configuration throughout.

Ghost pretraining uses G1 (stay/up/down), G2 (random and periodic movement), G3 (obstacle-aware and apple-collecting scripted runners), and G4 (frozen learned runners). Set `training.ghost_stages` to a subset or set `training.ghost_curriculum=false` to sample the configured stages directly. `training.runner_opponents` and `training.ghost_opponents` accept checkpoint paths. Each alternating round trains a runner against a frozen ghost, validates, then trains the ghost against the selected frozen runner. Competitive rounds add a second frozen runner, sample the learner slot and preserve shared apples and earliest-contact termination. Set independent rates with `runner.learning_rate` and `ghost.learning_rate`.

`training.scripted_probability` and `training.historical_probability` allocate opponent draws. The remaining mass selects the current champion. A missing historical alternative falls back to the current champion. Promotion requires an improved validation score on the same opponent panel. The bounded pool retains distinct selected policies. Strict progression stops at an unmet validation gate. Budget progression records the measured gate and carries the best available compatible policy forward. A phase-wide episode cap can end a phase before every scheduled round runs. Reports list each completed learner block.

Ctrl+C requests a checkpoint at the next supported episode boundary. Evaluation and the current episode finish before exit. Each run saves its resolved configuration, counters, selected policy, frozen pool, curriculum/round cursor, online/target, Adam, replay and random state needed for the next training episode. Episode-local randomness derives from the seed, phase, learner block and episode number. Resume uses the original directory and experiment. Examples for each phase follow.

```bash
python -m src.training.pipeline --phase runner --resume runs/escape-production/runner/latest.pt
python -m src.training.pipeline --phase ghost --resume runs/escape-production/ghost/latest.pt
python -m src.training.pipeline --phase adversarial --resume runs/escape-production/adversarial/latest.pt
python -m src.training.pipeline --phase competitive --resume runs/escape-production/competitive/latest.pt
python -m src.training.pipeline --phase all --resume runs/escape-production/competitive/latest.pt
```

A finished phase resumes idempotently. To increase a finished budget or change semantics, use a new output directory, pass the selected `PHASE/ROLE/best.pt` or final `PHASE/ROLE/last-training.pt` as weights, then set the new budget and hyperparameters. Fine-tuning copies compatible online weights, synchronizes the target, starts a fresh exploration schedule and clears replay by default. `training.optimizer="restore"` requires matching optimizer state, such as a full learner checkpoint. The new learning rate is applied to the restored optimizer. `training.replay="retain"` reuses compatible saved replay. One-on-one adversarial training can explicitly retain off-policy samples between opponent changes. Competitive training clears replay when its opponent distribution changes. `training.restart_exploration=false` carries a saved exploration schedule when available. Unknown schemas, role mismatches and incompatible hidden layers fail. Exact resume also rejects v4 training state. Each phase protects existing checkpoints from accidental new-run writes.

### Evaluation and release

```bash
python -m src.training.pipeline --phase evaluate --output-dir runs/escape-production
python -m src.training.pipeline --phase release --output-dir runs/escape-production
python -m src.training.pipeline --phase evaluate --match-runner random --match-ghost scripted
python -m src.training.pipeline --phase evaluate --match-runner models/release/runner.pt \
  --competitor scripted --match-ghost models/release/ghost.pt --split test --episodes 16
python -m src.main --play --mode spectator --runner-weights models/release/runner.pt \
  --ghost-weights models/release/ghost.pt
```

For custom matches each runner can be `stay`, `up`, `down`, `random`, `pattern`, `obstacle`, `scripted` or a historical policy path. The ghost accepts `scripted` or a checkpoint. Omit `--competitor` for one runner. The evaluation command writes `evaluation.json` or `matchup.json` with per-duration results, episode-level seeds, elapsed times, individual escape timestamps, early gate arrival, capture phase, window failure, actions, contacts, distances, pursuit recovery and inference timings. Replay, optimization and exploration are disabled.

Release selection evaluates pairs from phase winners, final learners and bounded history. It compares identical-runner matches and matches with a scripted competitor on identical validation maps, using target match length, early AI captures, capture-free frequency and slot capture balance. The winning pair alone receives a held-out assessment. Packaging verifies files and metadata, reloads policies on CPU, exercises terminal rules, and renders competitive, solo and spectator modes through SDL. Set `--release-dir` to choose the destination and `--assessment-seed` for a fresh final held-out panel after rehearsals. The workflow preserves prior releases and stores replay/optimizer state only in training directories. Technical verification permits budget-limited demonstration policies. Human difficulty is measured separately with actual players.

## Game Mechanics

| Mechanic | Runner | Ghost |
|---|---|---|
| Automatic horizontal movement | Forward | Forward, matching, braking or reverse |
| Vertical movement | Controlled | Controlled |
| Obstacle collision | Speed penalty | Ignored |
| Apple collection | Speed boost | Speed boost |
| Objective | Escape or outlast a captured competitor | Capture an active runner |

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
| Legacy curriculum duration (s) | 30 | 60 | 90 |
| Section spacing, leading edge to leading edge | 340–500 | 260–380 | 220–300 |
| Minimum raw gap / center interval height | 140 / 102 | 100 / 62 | 80 / 42 |
| Stationary-lane window (sections) | 8 | 6 | 4 |
| Boundary probability per side in random partitions | 0.45 | 0.65 | 0.85 |
| Apple section probability / detour preference | 0.80 / 0.15 | 0.65 / 0.25 | 0.60 / 0.40 |
| Boost duration (s), multiplier 1.35 | 1.25 | 2.5 | 1.15 |

All presets use a 720-unit world, 2–3 passages, 24–44-unit obstacle widths, a 24-unit minimum obstacle height, and up to two apples per section. Boundary probability controls proposals. Reachability and fallback selection affect the observed frequency.

### Reverse travel and world retention

Cleanup discards objects whose right edge is more than 300 units behind the rearmost participant's left edge. A reversing ghost can take its left edge back to the trailing runner's left edge minus that buffer, subject to the world origin. A ghost already behind this floor can brake in place or advance. The floor never pushes it forward. Runners advance monotonically, so every past cleanup cutoff stays behind both the runners and the ghost's reachable region.

During pursuit, generation continues beyond the leading participant using the seeded section cursor. The final stretch seals that cursor. A missed apple remains collectible on the way back. A consumed apple is removed once, and the cursor never reissues its section. Live geometry covers the participant spread, one cleanup buffer and the lookahead, plus sections intersecting the edges. Minimum section spacing, speed limits and the configured match duration bound the number of live sections. Widely separated participants require more memory than a tightly grouped chase.

### RL contract

Observation version **4** contains 91 masked `float32` features in `[-1, 1]` and three vertical actions, `MOVE_UP`, `STAY` and `MOVE_DOWN`. The layout is nine own features, two eight-feature opponent slots, eight six-feature obstacle slots and six three-feature apple slots. The apple block starts at index 73. Version-3 models require their original encoder or retraining. Indices below are zero-based and opponent indices are relative to the start of each eight-feature record.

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

The training pipeline uses two opposing reinforcement learning policies.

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

The runner uses Double DQN with an optional standard DQN target.

The two agent types share learning infrastructure but maintain
independent neural network weights and training configurations.

### Training Strategy

1. Independent runner training.
2. Independent ghost training against scripted opponents.
3. Training against pretrained opposing policies.
4. Alternating adversarial training with frozen opponents.
5. Competitive training with two runners and one ghost.
6. Evaluation and deployment of selected checkpoints.

## Game Modes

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

Python 3.12 is recommended. On a fresh checkout, create the project environment if it does not exist. On the event laptop, activate the existing environment.

```bash
python3.12 -m venv .ghost
```

Activate the virtual environment.

Bash:

```bash
source .ghost/bin/activate
```

Fish:

```fish
source .ghost/bin/activate.fish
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
project_python="$PWD/.ghost/bin/python"
baseline_dir=$(mktemp -d)
git -C ../.. archive c592a100a6b97036116d6153fb65b6d4df8ff221:projects/ghost-chase | tar -x -C "$baseline_dir"
(
  cd "$baseline_dir" || exit 1
  "$project_python" -m src.training.evaluate_balance --runner scripted --ghost scripted --runners 1 --difficulty all --episodes 16 --seed 42 --output /tmp/m071-solo.json
  "$project_python" -m src.training.evaluate_balance --throughput --difficulty normal --runners 2 --episodes 100 --seed 42 --output /tmp/m071-throughput.json
)
```

At M07.2 the full suite passed **735 tests**, including the official Gymnasium checks for runner and ghost learners, three PettingZoo parallel configurations and dummy-SDL rendering. Generation tests still exercise 6,000 seeded sections, 500 forced-fallback sections and 576 swept maximum-speed waypoint crossings. Pursuit tests exercise 30, 60 and 120 Hz. Fixed-frequency runs replay exactly. The timestep affects the discretization of acceleration.

## M08 verification and M09 runner pretraining

The production Gymnasium adapter drives both rollout and evaluation. One decision applies one of three vertical actions for up to four 60 Hz ticks. Capture and the game's own timeout are terminal. An external decision limit returns the last playable observation and the DQN bootstraps from it.

The M08 changes are in `src/agents/dqn.py`, the observation encoder, the Gymnasium reset adapter and the observation/benchmark tools. M09 splits validated environments and seed panels (`runner_env.py`), gates and stage transitions (`curriculum.py`), rollout (`trainer.py`), measurement (`metrics.py`, `evaluation.py`), storage (`checkpoint_manager.py`) and CLI parsing (`train_runner.py`) under `src/training/`. The regression suites are `test_curriculum.py`, `test_training.py`, `test_evaluation.py` and `test_checkpoint_manager.py`, alongside the M08, pursuit and observation tests. Model ignores are in `.gitignore`.

### DQN and observation audit

The default agent has 91 inputs, ReLU hidden layers of 128 and 128 units, and three linear Q outputs (28,675 parameters). Each role owns its networks, replay and Adam optimizer. The online network chooses the Double DQN next action and the frozen target evaluates it under `no_grad`. The standard DQN option takes the target maximum. Regression tests exercise both formulas, terminal and truncated masks, selected actions, and independent frozen policies.

Default learning settings are Huber loss, Adam at 0.0003, gradient norm clipping at 10, gamma 0.99, batch 128, and 100,000 replay slots. At each executed transition the agent stores the sample and increments its global counter. Every fourth transition it can optimize once after both the 5,000-sample warmup and batch requirement are met. Every 1,000th transition it copies online weights to target after any scheduled update. Epsilon decreases linearly from 1 to 0.05 over 100,000 transitions. Greedy evaluation consumes neither exploration draws nor replay samples.

The coverage audit ran one runner and one ghost on seeds 42–65 per difficulty and policy pair. It compared the encoded walls with all walls in each of the next two generated sections at every decision. The table gives the percentage of **incomplete second sections under v3**, ordered runner / ghost. Every first section was complete.

| Difficulty | Both random | Both scripted | Maximum walls in two sections |
|---|---:|---:|---:|
| Easy | 5.19% / 4.83% | 7.62% / 6.35% | 8 |
| Normal | 10.68% / 10.35% | 8.33% / 8.10% | 8 |
| Hard | 1.08% / 0.97% | 0.88% / 0.95% | 7 |

**Schema v4** retains section ordering by leading edge, then top. The presets generate up to three passages and four walls per section. Eight slots cover both sections, including the section currently intersecting the runner. Across 134,288 observer-decisions on the same maps, v4 had zero incomplete first or second sections. Further geometry in the lookahead frequently exceeds eight slots. Six apple slots retained 623,579 of 677,459 visible apple instances. They missed zero runner apples in the next two sections. For a ghost, nearest-first ordering on both sides displaced 21 such instances during random play. Ghosts can collect behind themselves and pass through walls. The audit JSON includes per-role histograms, denominators, lookahead overflow and apple counts. [v3 audit](docs/m08-coverage-v3.json) · [v4 audit](docs/m08-coverage-v4.json)

### Hardware and verification

The M09 suite passed **814 tests, 0 failed, 0 skipped** on the GPU-visible host. M08 agent tests passed 45/45 and M08 integration tests passed 3/3. Compilation passed. Both official Gymnasium learner checks, three PettingZoo parallel configurations, keyboard controls and dummy-SDL rendering passed. The import guard loaded the core with numerical and RL libraries blocked, then all modules with graphics/CV blocked and CUDA uninitialized. CPU resumption matched the uninterrupted online/target weights, replay data and RNG, counters, subsequent maps and gameplay. A separate restore of the delivered 400,000-step checkpoint executed four more decisions and one optimizer update in a temporary directory. The delivered frozen R4 snapshot also completed a Gym match against the scripted ghost. Tests exercised Ctrl+C, TensorBoard event readback, atomic save failure, retention, boundary advancement, CPU ↔ CUDA loading and subsequent optimizer updates. The restricted sandbox hid the GPU. Host testing exercised the RTX directly.

The Intel Core i7-13800H and RTX 4080 Laptop GPU ran PyTorch 2.8.0+cu128 on Linux with CPython 3.12.16. Each row is a separate process, run sequentially with 4,096 decisions, batch size 128 and the 91-feature network. The real rollout includes the Gym wrapper, observation encoding, agent, optimizer and gameplay accounting. The stationary column times the wrapper alone with fixed actions. Short benchmark timings depend on host load and power state.

| Device / CPU threads | Greedy actions/s | Batched actions/s | Replay batches/s | Synthetic transitions/s | Synthetic updates/s | R1 rollout decisions/s | R1 rollout updates/s | Stationary decisions/s | Peak process RSS¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU / 1 | 16,822 | 604,786 | 28,046 | 1,404 | 351 | 853 | 207 | 3,752 | 650 MiB |
| CPU / 4 | 16,513 | 854,784 | 28,508 | 1,679 | 420 | 963 | 233 | 3,749 | 649 MiB |
| CUDA / 1 | 7,174 | 755,396 | 8,039 | 1,167 | 292 | 733 | 178 | 3,764 | 1,329 MiB |

¹ RSS is sampled after the microbenchmarks. CUDA peak tensor allocation there was 18.1 MiB. The host driver executed real kernels and checkpoint transfers. PyTorch emitted an NVML initialization warning. Four CPU threads were fastest on this rollout benchmark. The learning experiment uses one thread for reproducibility. A separate CPU profile over 2,400 R1 decisions recorded 2.37 s cumulatively in Gym stepping (0.53 s in the encoder) and 1.88 s in 600 optimizer updates. These profiled timings include instrumentation overhead. The measured rollout supports keeping collection synchronous.

### Curriculum and selection

| Stage | Environment | Required validation results |
|---|---|---|
| R1 | Solo Easy, 16 s, no apples. Gaps ≥140 units, sections 340–500 units apart. | ≤7.5 penalties/min, ≥20% collision-free episodes, ≥75% of crossed sections clean |
| R2 | Solo Normal, 24 s, no apples. Gaps ≥100, sections 260–380 apart, stationary window 6 and boundary proposal probability 0.65. | ≤10 penalties/min, ≥75% clean sections, mean longest consecutive clean streak ≥4 |
| R3 | Solo Normal, 30 s, apple probability 0.85, up to two distinct reachable passage centers per section | ≥12 apples/min and ≤10 penalties/min |
| R4 | Scripted ghost, ordinary Easy and Normal matches. Normal training probability ramps from zero to 50% by the minimum transition count. | Easy survival ≥75%, Normal ≥40%, each ≤10 penalties/min |
| R5 | Scripted ghost, uniformly mixed Easy, Normal and Hard. Half of training layouts shorten the lead by 10%, use boundary probability 0.75 and add 30 units to maximum section spacing. | Survival ≥75% / 50% / 12.5% respectively, each ≥6 apples/min and ≤10 penalties/min |

All durations, pressure changes and obstacle parameters pass the existing configuration and generation checks. R1–R3 set solo time and timeout rewards to zero because every completed solo policy earns those constants. The existing per-event collision and apple rewards carry the learning signal. R4–R5 use the ordinary reward system, including distance shaping. At 15 Hz, gamma 0.99 gives a half-life of 4.60 seconds and a geometric horizon of roughly 6.67 seconds. This spans several obstacle decisions. A survival reward 30 seconds away has only about 1% of its face value, which makes the empirical chase evaluations important.

Thresholds use 24 paired validation maps per difficulty. R1 random/stationary/scripted penalties per minute were 15.31/16.56/0. R2 measured 23.44/27.29/0. On R3 the random policy collected 3.50 apples/min with 24.42 penalties/min, and the scripted policy collected 37.25 with zero penalties. The navigation gates demand a substantial reduction in collisions, and the apple gate demands improvement with safe passage. On R4 the scripted runner survived 100% Easy and 79.17% Normal. On R5 it survived 100%, 83.33% and 25%, while the random policy survived zero on each difficulty. These samples motivate the thresholds and leave considerable uncertainty on Hard. [Calibration measurements](docs/m09-calibration.json)

Progression requires at least 20,000 stage transitions, 30 episodes, and two consecutive passing validations. Defaults evaluate 24 maps per difficulty every 10,000 stage transitions at the next episode boundary. R1–R4 have 400,000-transition caps and R5 has 800,000. Validation at the cap still counts. A failed stage stops as `exhausted` with a full snapshot. An invocation budget can stop earlier with status `training`. A mastered fixed stage stops. Automatic progression retains online weights, Adam state, learning rate and global counters. It clears replay, warms up again, synchronizes the target, and starts a new exploration schedule at the larger of current epsilon and 0.35. Stage-local counts and success streak restart.

Stage-specific game, world, physics and reward parameters can be set in an `env_overrides` object. Supply the same `--curriculum` to standalone evaluation when using a custom environment. Stage settings can be overridden with `--curriculum path.json`. For example, `{"R2":{"max_steps":500000,"reset_replay":true,"restart_epsilon":0.4}}`. An explicit `null` epsilon restart preserves the running schedule. The per-stage `gates` object maps each applicable difficulty to its metric thresholds. `--eval-interval` and `--eval-episodes` override those fields for all stages.

Stage bests use lexicographic gameplay scores. R1/R2 favor fewer penalties, then clean sections and collision-free episodes. R3 ranks policies meeting its penalty ceiling first and maximizes apples among them. R4/R5 maximize worst-difficulty survival, then mean survival, fewer penalties, and more apples. The overall best is selected only from R5 validation. Fixed held-out tests never participate in selection.

### Bounded learning experiment

One runner trained on CPU with one PyTorch thread and seed 42 for **400,000 transitions**. The first invocation stopped at 120,000 transitions on a natural R1 episode boundary. The second restored the full checkpoint and ran 280,000 more. The run completed 1,490 episodes, including the externally truncated last episode, 1,599,535 simulation ticks, 98,003 Adam updates and 403 target synchronizations. Final epsilon was 0.05. Active trainer time was 658.67 s (607.3 transitions/s), including 165.58 s of validation and 0.80 s of full checkpoint saves. Rollout and optimization occupied 487.27 s. All rates here come from the actual trainer.

| Stage | Episodes | Transitions | Entry → selected validation result, 24 maps per difficulty | Outcome |
|---|---:|---:|---|---|
| R1 | 900 | 216,000 | 18.91 → 2.34 penalties/min, 35.6% → 93.0% clean sections, 0% → 50% collision-free episodes | Mastered on validation |
| R2 | 102 | 36,720 | 13.44 → 1.25 penalties/min, mean longest clean streak 5.42 → 15.21 sections | Mastered on validation |
| R3 | 81 | 36,450 | 1.33 → 23.33 apples/min, 24.58 → 5.58 penalties/min | Mastered on validation |
| R4 | 407 | 110,830 | Easy survival 8.3% → 75.0%, Normal 0% → 4.2% | Below Normal's 40% gate |
| R5 | 0 | 0 | Transfer evaluation only | Pending |

The first three selected snapshots are the stage-mastery snapshots. The R4 policy at step 362,518 ranked first among scheduled validations. Its validation actions were 32.5% up, 38.5% stay and 29.0% down. At the invocation limit, independent greedy validation of the latest weights gave 87.5% Easy and 4.2% Normal survival. R4 still had zero consecutive successful validations. Its remaining stage budget is 289,170 transitions. The overall R5 policy is pending.

Per-episode mean Huber loss ranged from 0.0011 to 0.198 across stages. Episode mean selected Q ranged from −0.610 to 2.575, and mean pre-clip gradient norm ranged from 0.021 to 1.330. The last episode averaged loss 0.0677, Q 2.499, target 2.491, and gradient norm 0.819. These are episode aggregates. The rollout and optimization checks reported finite data throughout.

**Held-out performance.** Each row below uses 24 maps shared by all six policies. The last three rows use the R4 snapshot on R5's mixed-pressure panel.

| Task and metric | Stationary | Always up | Always down | Random | Scripted | Selected runner |
|---|---:|---:|---:|---:|---:|---:|
| R1 penalties/min ↓ | 17.19 | 19.84 | 18.13 | 17.34 | 0 | 5.94 |
| R2 penalties/min ↓ | 27.29 | 26.77 | 27.29 | 24.69 | 0 | 0.94 |
| R3 apples/min ↑ | 0 | 0 | 0 | 4.75 | 38.83 | 22.92 |
| R3 penalties/min ↓ | 27.42 | 26.25 | 27.00 | 23.42 | 0 | 3.83 |
| R4 Easy survival ↑ | 0% | 0% | 0% | 0% | 100% | 79.2% |
| R4 Normal survival ↑ | 0% | 0% | 0% | 0% | 83.3% | 4.2% |
| R5 Easy survival ↑ | 0% | 0% | 0% | 0% | 100% | 75.0% |
| R5 Normal survival ↑ | 0% | 0% | 0% | 0% | 70.8% | 4.2% |
| R5 Hard survival ↑ | 0% | 0% | 0% | 0% | 16.7% | 0% |

The R1 snapshot cleared 82.0% of held-out sections, but only 2/24 episodes were entirely collision-free, compared with 12/24 on validation. On ordinary R4 maps the selected runner's mean/median survival was 28.60/30.00 seconds on Easy and 18.28/14.15 on Normal. It was captured in 5/24 and 23/24 matches respectively. On the mixed-pressure Hard panel it lasted 5.18 seconds on average (median 4.19). Replaying the R4 snapshot on held-out solo maps yielded 3.91 R1 penalties/min, 5.94 R2 penalties/min and 23.58 R3 apples/min with 5.83 penalties/min. Navigation and apple collection transfer, while reliable evasion on Normal and Hard remains open. One training seed and 24 evaluation maps per cell limit the precision of these measurements. [Per-stage history, action distributions, all baseline metrics and policy hashes](docs/m09-experiment.json)

The following commands reproduce both invocations in a fresh directory.

```bash
python -m src.training.train_runner --device cpu --threads 1 --seed 42 \
  --max-steps 120000 --eval-interval 12000 --eval-episodes 24 --checkpoint-interval 100 \
  --retention 2 --replay-capacity 50000 --batch-size 128 --warmup-steps 2000 \
  --epsilon-decay-steps 80000 --output-dir models/runner/reproduction --log-dir runs/reproduction
python -m src.training.train_runner --resume models/runner/reproduction/latest.pt --max-steps 280000
```

The experiment's portable, 118,413-byte R4 controller is at `models/runner/stages/R4/best.pt`. The original M09 code can resume `models/runner/latest.pt`; in v5, pass it as `--runner-weights` for a migrated experiment. All binary artifacts and TensorBoard logs stay local.

### Running and resuming

Run from this project directory using its Python 3.12 environment with the pinned dependencies. On the verification machine, `source .ghost/bin/activate` selects it.

```bash
python -m pytest tests/test_m08_agents.py -q
python -m pytest tests/test_m08_integration.py -v
python -m pytest tests/ -q
python -m compileall -q src tests

python -m src.training.audit_observations --seed 42 --episodes 24 --legacy-v3
python -m src.training.audit_observations --seed 42 --episodes 24
python -m src.training.benchmark_dqn --device cpu --threads 1 --steps 4096 --environment
python -m src.training.benchmark_dqn --device cpu --threads 4 --steps 4096 --environment
python -m src.training.benchmark_dqn --device cuda --threads 1 --steps 4096 --environment

python -m src.training.train_runner --device cpu --threads 4 --seed 42 --episodes 10000 \
  --batch-size 128 --learning-rate 0.0003 --checkpoint-interval 100 --retention 2 \
  --output-dir models/runner/production --log-dir runs/production
python -m src.training.train_runner --device cuda --threads 1 --seed 42 --episodes 10000 \
  --output-dir models/runner/production-cuda --log-dir runs/production-cuda
python -m src.training.train_runner --stage R3 --fixed-stage --episodes 2000 --output-dir models/runner/r3
python -m src.training.train_runner --resume models/runner/latest.pt --max-steps 120000
tensorboard --logdir runs
python -m src.training.evaluation --stage R1 --policy models/runner/stages/R1/best.pt \
  --baselines --split test --seed 42 --episodes 24 --output /tmp/runner-r1-test.json
python -m src.training.evaluation --stage R5 --policy models/runner/stages/R4/best.pt \
  --baselines --split test --seed 42 --episodes 24 --output /tmp/runner-transfer.json
```

Every command accepts `--help`. Fresh runs require an output directory free of existing checkpoints. A resume restores the saved configuration, run identity, RNGs, validation panel and stage counters. Episode and transition budgets are **additional per invocation** and the first reached wins. With neither flag the budget is 10,000 episodes. A transition cap inside a match creates an external truncation, records the true final observation, counts that episode, and begins a fresh map on continuation. Exact uninterrupted equivalence applies to natural episode boundaries or the same planned truncations. Ctrl+C finishes the active episode and its boundary work before saving. After a process kill, the last completed snapshot is the recovery point. Resume an exhausted stage with an explicit extension, e.g. `--resume models/runner/latest.pt --extend-stage-steps 100000 --max-steps 100000`. To branch a historical snapshot supply a new `--output-dir`.

Simulation seeds for training, validation and testing occupy disjoint ranges of size 2³⁰. Training draws independent map and difficulty streams. Each evaluation resets dedicated environments with the same maps and variants for each policy. R5 alternates the two variants inside each difficulty panel. The evaluator supports stationary, always-up, always-down, seeded random, scripted and frozen learned policies. Logs include episode counts, action histograms, reward components, speed from horizontal displacement, boosted-tick fraction, crossed and clean sections, survival, and decision-end ghost distances. Rates pool simulated time across episodes. Survival and capture apply to completed pursuit matches. JSONL and TensorBoard also record learning metrics, throughput, checkpoint and evaluation costs. Terminal progress summarizes the last 20 episodes.

| File under output directory | Purpose |
|---|---|
| `latest.pt` | Atomic, full trainer checkpoint, including online/target networks, optimizer, replay arrays and cursor, exploration/replay RNG, CPU and active-device PyTorch RNG, run configuration, seed streams and best policies |
| `checkpoints/<transition>.pt` | Retained periodic snapshots, two by default |
| `stages/R*/boundary.pt` | Full snapshot at mastery or exhaustion |
| `stages/R*/best.pt` | Lightweight stage policy with schema, role, architecture and online weights |
| `best.pt` | Lightweight best R5 generalization policy, created when R5 is evaluated |

Atomic replacement and same-filesystem hard links bound redundant storage. All readers use PyTorch's restricted `weights_only=True` deserializer. Use trusted local artifacts. Training resumption checks role, dimensions, schema, hyperparameters and environment contract. Inference-only files contain no optimizer or replay.

A frozen controller uses the configuration of the match it will play. This example loads the selected R4 weights.

```python
from src.agents import FrozenPolicy
from src.config import create_config
from src.environment.multi_agent_wrapper import GhostChaseSingleAgentEnv

config = create_config("normal")
runner = FrozenPolicy.from_checkpoint("models/runner/stages/R4/best.pt",
                                      role="runner", config=config, device="cpu")
env = GhostChaseSingleAgentEnv(config, learner_id="ghost_0", runner_count=1,
                              include_ghost=True, opponents={"runner_0": runner})
try:
    observation, info = env.reset(seed=42)
    observation, reward, terminated, truncated, info = env.step(1)
finally:
    env.close()
```


## Models and Assets

Runner pretraining and event release artifacts are stored under:

- `models/runner/`
- `models/release/`
- `runs/<experiment>/<phase>/`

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

M09–M15 have executable training, evaluation, game and release paths. The legacy R1–R5 curriculum met R1–R3 validation gates. The event uses direct Hard fine-tuning and bounded learning. The engineering report records policy quality separately from implementation status.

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
- [x] M08 — DQN infrastructure and repository verification
- [x] M09 — Runner pretraining and direct Hard fine-tuning
- [x] M10 — Ghost training
- [x] M11 — Adversarial training
- [x] M12 — Competitive training
- [x] M13 — Final game modes
- [x] M14 — Evaluation and balancing
- [x] M15 — Club Fair release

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
