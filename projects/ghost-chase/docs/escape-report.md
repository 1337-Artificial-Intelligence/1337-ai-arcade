# Ghost Chase M15.1 engineering report

## Play and deployment

The club-fair profile starts on Hard at 180 seconds. The menu offers Quick Escape (60 seconds), Standard Escape (120 seconds) and Endurance Escape (180 seconds) independently of Easy, Normal or Hard physics. The simulations run at 60 Hz and controllers normally act every four ticks. Keyboard play and spectator mode use greedy, inference-only policies on CPU. The green exit and the live escape clock use simulation state.

## The finite course

At the start of the configured ten-second preview, the simulator seals the generator's section cursor. It places the entry plane 240 units beyond the furthest right edge of an active runner, the ghost, any retained obstacle or any retained apple. A configured minimum preview distance from the leading runner can move it further out. The centered aperture is 180 units high and the portal is 64 units deep. Placement consumes no random numbers. Previously generated sections retain their certified passages, apples and collision state. Cleanup continues behind the trailing active participant. Reverse pursuit retains its existing physical floor. An escaped runner no longer holds old geometry in memory.

The entry plane stops automatic horizontal runner motion while vertical steering, boosts, collisions and ghost pursuit continue. A runner's entire diameter must fit inside the opening. Runners can align while the exit is locked or slide along the gate once it opens. The ghost can enter the approach and reach the rear wall. Only eligible runners can escape. There is no gap between the final simulation tick of survival and the first eligible instant. Pausing advances neither clock.

**Window bound.** At unlock, for each eligible runner the simulation adds the time to cover its remaining horizontal distance at minimum penalized speed, the time to align from either vertical boundary, and one decision interval. It uses the largest of these bounds and the configured eight seconds, rounds up to a simulation tick and fixes one common deadline. At Hard the base, slowed and apple-boosted runner speeds are 250, 150 and 337.5 units/s. For a 16-unit-radius runner the center must enter y = 286…434. Alignment from a wall requires at most 270/300 = 0.90 seconds. Capture remains possible throughout. A fixed-window option validates a more conservative worst-case bound for the longest selectable/sampled duration.

In a controlled spread test, a scripted runner and an always-up runner traversed four Hard maps per duration with ghost capture disabled. Their observed separations at unlock were 6,404–6,933 units at 60 seconds, 14,511–15,206 at 120 and 22,225–23,653 at 180. The resulting shared windows were 43.7–47.2, 97.7–102.4 and 149.1–158.7 seconds respectively. The scripted runner escaped on every map. The always-up runner missed the vertical opening. This stress test explains why an unusually spread-out match can run considerably past the selected challenge time.

## Outcomes and event order

| Event | Runner under assessment |
|---|---|
| Survival clock reaches zero | The gate unlocks. An aligned runner already against it may enter at this instant. |
| Enters the unlocked aperture | Wins immediately as an individual. Human gameplay presents the result. |
| Other runner enters first | Remains active with the ghost. |
| Ghost captures the other active runner first | Wins. |
| Ghost captures this runner | Loses. |
| Ghost captures both active runners together | Draws. |
| Escape window closes before entry | Loses. A prior escape remains a win. |
| Human leaves an unfinished match | Aborted. |

The simulator sweeps trajectories, splitting the ghost and runner paths at their respective wall-contact times. For each runner, first physical contact determines capture or escape. Capture wins a genuine same-runner tie within the existing normalized-tick tolerance of 1e-9. Independent simultaneous entry by the other runner stands. At the earliest eligible capture, movement stops at the fractional contact positions. Simultaneous first captures draw. Entries and captures at the exact escape deadline precede expiration. Within-tick entry is recorded as a fractional simulation tick. If everyone escapes, the last entry ends the world. The ghost succeeds only on capture. Individual retirement removes actions, apple claims, penalties and pursuit eligibility while retaining result history.

## Learning interfaces and migration

The encoder appends 11 values to the original 91-column v4 layout. Schema **v5 has 102 float32 values** and the default network is **102 → 128 → 128 → 3**, with 30,083 parameters. The original own/opponent, eight obstacle and six apple slots keep their order and normalization. Previously invisible states at the gate are described by the extension.

| Column | Meaning |
|---:|---|
| 91 | Escape enabled |
| 92–93 | Absolute remaining survival time and chosen challenge duration, each encoded as seconds / (seconds + 180) |
| 94 | Door present, also indicating the final stretch has begun |
| 95–97 | Signed exit dx divided by (absolute dx + lookahead), relative exit y divided by world height, aperture height divided by world height |
| 98–99 | Unlocked flag and remaining open-window seconds / (seconds + 8) |
| 100–101 | Another runner has escaped, observer has reached its own horizontal boundary |

The old fractional survival clock remains at column 7. For example, 30/60 and 90/180 have identical relative time, but distinct values in column 92. Presence flags distinguish missing opponents from active nearby opponents. Controller type is absent.

An explicit weights initialization or frozen inference load accepts a compatible v4 role. The migration copies all old first-layer columns and biases, zeros the 11 new columns and preserves every subsequent layer. The mathematical Q-function is identical at initialization. Tests check the columns exactly and compare Q-values and greedy actions on CPU and CUDA. Batched floating-point kernels can differ by rounding. The pre-expansion files remain in the survival archive. Compatible v5 exact resume restores the saved optimizer, online/target weights, replay, RNGs, opponent pool, exploration, progression and environment. V4 is a warm start with synchronized target, restarted exploration and fresh replay/optimizer.

The club schedule draws one duration at episode reset with weights 0.25/0.25/0.50. The duration stream is keyed by seed, phase, block index and episode counter, all restored at supported checkpoint boundaries. It does not perturb map or opponent RNGs. All four training phases share this path. One learner changes at a time. Runners and ghosts can practice the physical gate from seeded near-exit starts in independent pretraining (10% for the event profile). Alternating training and assessment use ordinary starts. The legacy navigation curriculum retains its stage-specific survival/navigation objectives.

Successful entry pays +20 to that runner and window failure pays −20. Ghost failure without a capture pays −20. Ordinary time, apples, obstacles, capture, draw and opponent-capture components retain their configured values. Unlock alone gives no terminal bonus. Optional exit shaping pays the difference in a bounded horizontal potential; waiting or vertical oscillation produces zero. PettingZoo returns the escaped agent's terminal observation and reward once. Remaining controls stay held until the decision boundary. External decision caps are truncations and retain valid bootstrap observations. Gamma is configurable independently: the event runner uses the earlier 0.995 candidate and the ghost uses 0.99.

## Presentation

The keyboard setup menu uses Up/Down for mode, Left/Right for difficulty and Tab for duration. It shows the selected duration and mode description. The locked gate has a green frame, lock and EXIT label. Unlock opens the panels and lights the portal. Entry plays a short portal effect. The final stretch adds green light and a directional countdown. A smooth red edge warning responds to Euclidean ghost distance from either direction. Apple pickups, slowdown, trails, remaining modifier time and the optional sound/shake effects use simulation events. No renderer or audio objects are allocated by headless training.

The HUD reports survival or escape time, phase, identities/status, horizontal speed, apple/hit counts and current ghost separation. Color markers place all entities on a physical axis. Before placement there is a separate elapsed-time bar. After placement the axis ends at the fixed gate. Results show the exact personal reason, challenge and survival time, time in escape where applicable, counts and nearest measured ghost separation. Enter restarts, Tab changes settings, Esc returns to the menu and Q quits. Restart clears effects, modifier state, clocks and match statistics. Spectator mode follows a remaining runner if runner 0 has escaped. Match results are authoritative before any presentation animation plays.

## Production commands

From the project directory, use a fresh output directory for a new experiment. The first two commands below initialize from the M15 survival pair; both also accept native v5 policies. Staged handoffs use the selected prior champions and historical pools.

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
make tensorboard OUTPUT_DIR=runs/escape-production
```

Run TensorBoard from a second activated terminal during training. To run all phases in sequence, use `make train-all OUTPUT_DIR=runs/escape-production-all RUNNER_WEIGHTS=models/release/runner.pt GHOST_WEIGHTS=models/release/ghost.pt`. Set `STEPS` per independent phase or per learner per alternating round, and `ROUNDS` for alternating phases. `DURATION=120` fixes training or evaluation to 120 seconds. The README includes nested CLI overrides, opponent selection, effects switches, playtest logging and per-phase resume commands. For example, `python -m src.training.pipeline --phase all --resume runs/escape-production/competitive/latest.pt` resumes from the competitive boundary and continues through packaging.

For a local restoration of the previous game, extract the preserved M15 archive into a separate directory with the existing environment activated:

```bash
mkdir -p runs/survival-fallback
unzip -n models/release-survival-m15/ghost-chase.zip -d runs/survival-fallback
(cd runs/survival-fallback && python -m src.main --play)
```

The original ZIP SHA-256 is `462722f8b5959caed14f8e73f5c39038486bcb665193eaa75d4becdd7e240c1a`.

## Implementation map

| Area | Files |
|---|---|
| Shared environment, presentation and training configuration | `src/config.py`, `src/training/experiment.py`, `configs/{club-fair,smoke-test,extended,bounded-demo,navigation-demo,survival-only}.toml` |
| Finite course and outcomes | `src/environment/{escape,entities,environment,obstacle_generator,physics}.py` |
| Learning, frozen policy loading and evaluation | `src/environment/{observations,rewards,multi_agent_wrapper}.py`, `src/agents/dqn.py`, `src/training/{fair_trainer,policies,match_evaluation,audit_observations}.py` |
| Play and presentation | `src/main.py`, `src/game_modes/{controllers,human_playing}.py`, `src/graphics_engine/graphics_engine.py` |
| Release and operations | `src/training/{pipeline,release,release_checks,benchmark_escape}.py`, `Makefile`, `.gitignore`, `README.md`, `models/release/`, `models/release-survival-m15/` |
| Tests | `tests/test_escape.py`, `tests/fixtures/short-match.toml`, schema and pipeline assertions in `tests/test_{observations,pursuit,m08_agents,fair_pipeline}.py` |

## Reproduction notes

The release manifest contains independent held-out map seeds, individual match events, measured rates and latency, both policy hashes, the hash of the resolved configuration and policy provenance. Graphical assets consist of existing Pygame primitives and runtime-generated tones. The package contains its own source and playback requirements. The native game, RL wrappers and simulator all share the event configuration. Manual difficulty, keyboard-to-display latency and loudspeaker output require an in-person playtest.

## Verification and policy selection

The original GPU-visible regression suite passed **850 tests**. The final GPU-visible suite passed **896 tests, zero failures and zero skips** in 111.67 seconds. It includes the official Gymnasium environment checker and PettingZoo parallel API checker, exact checkpoint resume for all four learning phases with sampled durations, native v5 save/load, CPU and CUDA migration, deterministic finite generation, reverse retention, boost/penalty arrivals, simultaneous events, fractional terminal clocks, individual-agent retirement, truncation, menu controls, restart and pause. Controlled tests include the 10,000-unit separation case and gated physical entry at every event duration.

Separate CPU and CUDA smoke runs each trained 112 transitions. The runner used 16, ghost pretraining used 32 across G1–G4, one adversarial round used 16 per side and one competitive round used 16 per side. Each run executed 28 DQN optimizer updates, evaluated 16 candidate pairs across all three durations and exported both inference policies. Explicit smoke profiles disabled mastery assessment. Phase summaries, checkpoints, TensorBoard data, evaluation and smoke releases are under `runs/m151-final-cpu` and `runs/m151-final-cuda`.

The event selection compared the bounded CPU candidates with both migrated M15 incumbents. Four pairs played identical validation maps at all three durations with exchanged slots and both mirror and scripted-competitor lineups. The best score was −0.7837 for the **migrated M15 runner and briefly updated G4 ghost**. The corresponding scores for both brief-training candidates, the brief-training runner with the migrated ghost, and both migrated incumbents were −1.2702, −1.7272 and −2.1443. The selected runner retains the original policy function at initialization. The ghost candidate had two G4 updates on eight transitions in that block. These measurements establish which demonstration pair won this comparison; full production learning and human difficulty assessment remain outstanding.

Independent held-out assessment used three maps per duration and both slot assignments for competitive play. Each row below therefore contains six mirror matches, six scripted-competitor matches and three solo scripted-runner matches.

| Challenge | Two learned runners, median match | Mirror captures before unlock | Learned runner escapes in mirror | Scripted competitor escapes first | Solo scripted runner escapes vs release ghost |
|---|---:|---:|---:|---:|---:|
| 60 s | 16.89 s | 6/6 | 0/6 | 3/6 | 2/3 |
| 120 s | 16.92 s | 6/6 | 0/6 | 3/6 | 2/3 |
| 180 s | 19.69 s | 6/6 | 0/6 | 3/6 | 3/3 |

The learned runner also escaped in 0/9 solo matches against each of the scripted and release ghosts. With the scripted competitor it lost all 18 matches, including nine captures during the escape phase after the competitor retired. Across the mirrored panel the assessed runner won, lost and drew six games each. These are automated results on a small paired panel. No human win rate has been measured.

The event ZIP is **376,606 bytes**, SHA-256 `8be5a3f32c56b3829c30bcd47d060514dc4c5066951de0b5d0ddb44a7195ae85`. A clean extraction passed integrity checks, matched every packaged Python source to the workspace, loaded and rendered competitive/solo/spectator with CUDA hidden, verified outcome rules and completed scripted practice escapes at 60/120/180 seconds. An additional launch blocked Gymnasium, PettingZoo, TensorBoard and computer-vision packages. The archived survival ZIP also launched independently. The installed game then ran on the physical Wayland display using CPU inference. No production or historical training checkpoints were overwritten.

| Installed policy | File SHA-256 |
|---|---|
| Runner | `173d4a709ac042d5481c3be2ce7d1430cb1b7bf8237b65ec87f4177c0ddb59d2` |
| Ghost | `e4d7654b35c86bc84843144f631e42ca427367c76b8e660c72028d7c36250010` |

**Frame times.** The installed competitive game rendered 120 Wayland frames at p50 **10.89 ms**, p95 **12.23 ms**, p99 **13.93 ms** and mean **11.13 ms**. The prior release measured 14.06 ms p95 on the same host. In the clean extracted archive using SDL dummy, competitive/solo/spectator p95 values were 11.04/9.53/10.97 ms respectively. The verification loop times stepping, decision, drawing and presentation. It does not measure human input latency.

## Headless performance

Back-to-back runs used the archived M15 source and the M15.1 workspace on the same laptop, four PyTorch threads and the same M15 policy files (migrated in the new run). Both used the 180-second Hard workload. The raw and wrapped columns use fixed actions and three repetitions. Each learning figure covers 1,500 real environment decisions, 128-transition warmup and 344 optimizer updates; it excludes validation and serialization. The event configurations and resulting episode lengths differ, so learning throughput is a workload comparison.

| Measurement | M15 survival | M15.1 escape |
|---|---:|---:|
| Raw competitive simulation, ticks/s | 7,296 | 6,809 |
| Parallel RL wrapper, decisions/s | 1,101 | 1,026 |
| One-runner learning, decisions/s | 559 | 603 |
| One-ghost learning, decisions/s | 584 | 642 |
| Competitive runner learning, decisions/s | 461 | 454 |
| Competitive ghost learning, decisions/s | 499 | 469 |
| Single-observation frozen CPU inference, µs | 54.60 | 50.72 |

The raw and wrapped loops took about 7% more time per step. Both retain substantial headroom over 60 ticks/s and 15 decisions/s. A separate interleaved inference test at the **one-thread gameplay setting** measured 45.7 µs for both network sizes. During concurrent validation, four-thread single-vector timings varied substantially with host load. The game continues to use one CPU inference thread. Run `make benchmark STEPS=1500 THREADS=4` to reproduce the workload with the installed pair, or specify the archived policies using `RUNNER_WEIGHTS` and `GHOST_WEIGHTS`. The held-out two-runner rollout with the release pair achieved approximately 734 decisions/s in the public assessment.

A separate fixed-action probe with real resets measured 6,811 ticks/s from ordinary starts and 8,800 ticks/s from seeded gate-practice starts (median of three 6,000-tick runs). The gate measurement includes the extra swept wall segments and retirement logic. The finite approach also contains fewer nearby objects and stops generating sections.
