# Ghost Chase club fair engineering report

December 9, 2026. The packaged competitive game runs on CPU with two frozen DQNs and keyboard input. Its Hard match limit is 180 seconds. On the final eight held-out maps, the ghost captured a runner in every identical-policy spectator match. Against a scripted competitor, the release runner was captured in 11 of 16 slot assignments and reached the deadline in five. Human difficulty remains unmeasured. [Release package](../models/release/ghost-chase.zip) · [Manifest and per-match measurements](../models/release/manifest.json)

## Implementation and file inventory

| Milestone | Delivered behavior | Implementation |
|---|---|---|
| M09 | Inspect full trainer and lightweight checkpoints, compare distinct runners on common Hard maps, initialize from validation and fine-tune directly against scripted pursuit | [Experiment configuration](../src/training/experiment.py), [checkpoint/controller adapters](../src/training/policies.py), [shared trainer](../src/training/fair_trainer.py) |
| M10 | G1 constant, G2 variable, G3 obstacle/apple-aware and G4 learned runner opponents, with curriculum and mixed modes | [Ghost entry point](../src/training/train_ghost.py), shared trainer |
| M11 | Alternate learners, freeze opponents throughout each episode, validate against a fixed panel, retain the best and sample bounded history | [Adversarial entry point](../src/training/adversarial_training.py), shared trainer |
| M12 | Train one of two symmetrically spawned runners or train the ghost against two frozen runners in the same simulation | Shared trainer and existing single-agent/parallel adapters |
| M13 | Competitive, solo and spectator modes, explicit files or labeled scripted demo, MM:SS timer, result reason, restart, local manual-playtest logging | [Main](../src/main.py), [session and graphical loop](../src/game_modes/human_playing.py), [HUD and menu](../src/graphics_engine/graphics_engine.py), [frozen loader](../src/agents/dqn.py) |
| M14 | Single- and two-runner panels, named or historical policies, seat exchange, contact/recovery statistics, timing, joint validation and a separate final assessment | [Match evaluation](../src/training/match_evaluation.py), [pair selection](../src/training/release.py) |
| M15 | Full pipeline CLI, CPU load and rendering checks, integrity verification, inference-only export, portable ZIP and summary | [Pipeline](../src/training/pipeline.py), [release workflow](../src/training/release.py), [outcome checks](../src/training/release_checks.py), [Makefile](../Makefile) |

Five TOML profiles cover the smoke test, club fair, extended training, the bounded rehearsal and the optional navigation experiment. The README documents every configuration group, CLI flag, Make target, resume path and controller name. The release directory contains two model files, resolved JSON, the manifest, summary and ZIP. Narrow ignore exceptions make the two release policies available for distribution. Existing M09 files remain in their original locations. [Profiles](../configs) · [Operating instructions](../README.md#training-and-release-operations) · [Pipeline regressions](../tests/test_fair_pipeline.py) · [Ignore rules](../.gitignore)

### Gameplay and learning contracts

A decision selects up, stay or down for up to four 60 Hz simulation ticks. Both runners advance under the same physics, share collectible apples, incur obstacle slowdowns and receive shuffled spawn positions. The ghost chooses vertical actions. Existing horizontal interception, acceleration, braking, reverse movement and target hysteresis remain active. Its encoded observations contain physical features and the current pursuit target. Controller identity stays outside the encoder.

The first swept capture ends a match. Human capture is a loss, opponent capture is a win, simultaneous capture is a draw, timeout is a win for both surviving runners and leaving is aborted. A contact at exactly the deadline takes precedence over timeout. The three-second countdown and paused frames consume zero simulation ticks. The original terminal and reward implementation already satisfied these rules.

Both release Q-networks have 91 inputs, two 128-unit ReLU layers, three outputs and 28,675 parameters. Each training block owns one learning network, target, Adam optimizer and replay buffer. Frozen opponents have one inference network. Regular DQN updates use Double DQN targets, Huber loss, clipping and periodic target synchronization. The optional navigation experiment also trained the runner on scripted action labels collected from visited states. All runtime decisions come from the selected frozen network or the human keyboard.

The v4 apple audit identified a capacity tradeoff. The ghost can reverse, so its six slots prioritize horizontal proximity on both sides. Nearby rear apples displaced 21 upcoming-section instances in the archived random-play audit. Runner views missed zero apples in the next two sections. A new seven-apple fixture reproduces the ordering and verifies signed relative positions. The observation layout and pretrained weights remain compatible. [Original audit](m08-coverage-v4.json)

### Checkpoints and progression

During a block, `latest.pt` contains learner and target weights, Adam, replay and its RNG, exploration state, CPU/device RNG, counters, opponent snapshots, incumbent, validation results and the resolved experiment. At a completed block boundary it records the selected champion, bounded pool, carry state and next block. `ROLE/last-training.pt` preserves the final learner including replay. `ROLE/best.pt` is a lightweight policy. SIGINT finishes the current episode and boundary work. Exact resume restores that state. A new fine-tune initializes from compatible weights, synchronizes its target and normally resets replay, optimizer and exploration. Optional restoration and retention are documented in the README.

Strict progression stops when its score threshold is unmet. Budget progression carries the best candidate forward and records the observed gate. The alternating budget counts transitions per learner per round. The default two rounds of 100,000 transitions per learner give 400,000 transitions for each alternating phase. The complete club profile allocates 1.2 million. The execution below used a smaller profile.

## Learning evidence

All ten M09 checkpoint files loaded. Three stage-boundary snapshots had the same online weights as their respective stage winners. The local `latest.pt` contained **520,000 transitions, 1,903 episodes and 128,003 optimizer updates**. R1–R3 had met their historical gates. On eight common full-strength Hard validation maps, all seven distinct policies had zero timeouts. The 494,802-decision archive had the longest mean survival at **8.36 s**, compared with **6.49 s** for latest and **4.87 s** for R4 best. It initialized the new Hard runner experiments. [All checkpoint comparisons](fair-initialization.json)

| Phase or comparison | Transitions | DQN updates | Completed work | Rollout decisions/s |
|---|---:|---:|---|---:|
| Hard runner, gamma 0.99 | 12,000 | 2,969 | 228 episodes | 660 |
| Ghost G1–G4 | 16,000 | 3,876 | 4,000 per stage, 111 episodes | 603–683 |
| Adversarial | 12,000 | 2,938 | One runner/ghost round, 70 episodes | 621 runner / 629 ghost |
| Competitive | 12,000 | 2,938 | One runner/ghost round, 104 episodes | 473 runner / 502 ghost |
| Gamma 0.995 comparison | 12,000 | 2,969 | Same starting weights, budgets and evaluation maps | 587 |
| Navigation comparison | 24,000 | 747 | Also 4,704 supervised optimizer steps | 713 |

The four-phase rehearsal collected **52,000 transitions**. The two bounded runner comparisons brought learning experiments to **88,000** before smoke tests and benchmarking. Phase elapsed times from run artifacts included evaluation and checkpointing. They were approximately 20.3 s for runner, 83.4 s for ghost, 22.9 s for adversarial and 30.5 s for competitive, or **331 transitions/s** across all four. Setup, the later pair tournament and packaging are excluded. The long matches against scripted runners dominated ghost validation time. A separate four-thread `make benchmark STEPS=1500` run with the final policies and 128-transition warmup measured 165 decisions/s for each competitive learner and 344 DQN updates per side. These measurements used different workloads and machine load. GPU utilization was not sampled during the short CUDA smoke run.

At 15 decisions/s, gamma 0.99 gives a geometric reward horizon of 6.67 s. Gamma 0.995 extends it to 13.33 s. An uncaptured 180-second runner receives 27 total undiscounted survival reward before apples, obstacle penalties, shaping and the +20 timeout reward. The baseline rewards stayed fixed. On the same four validation maps the baseline and alternate final learners survived **3.35 s and 3.72 s** on average against the scripted ghost. The expert-assisted final learner reached **3.81 s**. None beat the initial runner's **7.44 s** on that panel. The main runner phase retained its incumbent. Different results in competitive play determined the release choice.

The selected G1 policy captured stationary, always-up and always-down runners on all four validation maps per opponent. G2 also captured every random and periodic opponent in its panel. G3 captured half the obstacle-aware runners and zero apple-collecting scripted runners. G4 captured the learned runner on every validation map. The competitive runner's selected win rate was 50%, below its 60% gate. The competitive ghost captured at least one runner in every validation match. These are opponent-specific measurements from a small panel.

Across the main blocks the mean Huber loss ranged from **0.024 to 0.409** and mean selected Q from **−1.02 to +0.06**. Training logs contain losses, Q values, target values, gradient norms, exploration and replay counts. The release manifest includes both action histograms and the individual held-out matches.

## Pair selection and held-out results

The release tournament compared **12 runners × 5 ghosts**. Each pair played eight common validation maps with both role-to-slot assignments in two matchups, for 1,920 matches. The first matchup used two copies of the candidate runner. The second supplied an obstacle- and apple-aware scripted competitor. The ranking considered target duration, early AI captures, timeout frequency and capture balance across slots. The duration preference was 60 s, with a target timeout fraction of 0.25. These preferences guide selection and do not alter the three-minute rules. [All 60 scores and candidate identities](fair-pair-selection.json)

The winning **runner** was the 12,000-step gamma‑0.995 learner initialized from the 494,802-decision M09 archive. Its **ghost** was selected at the end of the 6,000-step competitive ghost block. Their validation medians were **11.72 s** with identical runners and **69.43 s** with a scripted competitor. Seven of the 16 scripted-competitor assignments timed out. The stronger one-on-one runner incumbent did not earn the highest joint score. The manifest records source checkpoint and exported-file SHA-256 hashes. [Policy provenance](../models/release/manifest.json)

Final assessment used a fresh held-out seed base of **20261210** after selection. Competitive panels contain 16 assignments across eight maps. Results across the two assignments of a map are correlated. Runner rates below are from the release runner's perspective, except in the scripted-runner row.

| Held-out Hard matchup | Runner win / loss / draw | Ghost capture | Timeout | Mean / median duration |
|---|---:|---:|---:|---:|
| Two release runners vs release ghost | 31.25% / 31.25% / 37.5% | 100% | 0% | 16.39 / 13.81 s |
| Release runner and scripted competitor vs release ghost | 31.25% / 68.75% / 0% | 68.75% | 31.25% | 69.86 / 10.69 s |
| Release runner vs scripted ghost | 0% / 100% / 0% | 100% | 0% | 3.90 / 3.19 s |
| Scripted runner vs release ghost | 100% / 0% / 0% | 0% | 100% | 180 / 180 s |
| Release runner vs release ghost | 0% / 100% / 0% | 100% | 0% | 10.99 / 9.61 s |

In the identical-policy panel the measured runner collected 2.75 apples/min, incurred 31.57 obstacle penalties/min and averaged 330.4 units from the ghost. Decision-end minimum distance was 34 units. The ghost collected eight apples, switched targets eight times and overtook runners 28 times. It recorded 26 same-runner returns or captures after an overtake. Runner up/stay/down counts were 655/477/2,808 and ghost counts were 1,590/774/1,576. Slot capture rates were 87.5% and 50%, counting simultaneous captures in both slots. The validation mirror panel had equal slot capture rates of 62.5%. The final eight maps are too few to estimate a persistent slot advantage.

The release runner remains vulnerable to obstacles and full scripted pursuit. The ghost struggles against competent apple collection. The large difference between mean and median in mixed competition comes from the five full-length timeouts. The scripted competitor survived all 16 assignments, including the five timeouts. An AI runner can still give a human an early win. Actual visitor win rate and perceived difficulty require keyboard matches with people.

## Technical verification

- The full GPU-visible suite passed **850 tests, zero failures and zero skips**. Coverage includes the existing Gymnasium and PettingZoo checks, import safety, replay/RNG equivalence, frozen opponents, alternating and competitive handoffs, configuration errors, final-tick contact, explicit model loading and release integrity. The new pipeline test file has 34 regression cases.
- Both CPU and CUDA ran end-to-end smoke profiles. Each collected 16 runner, 32 ghost, 32 adversarial and 32 competitive transitions, exercised each handoff, evaluated candidates, exported a verified release and loaded policies on CPU. Smoke mastery assessment was disabled. The host exposed PyTorch 2.8.0+cu128 and one CUDA device.
- The CPU continuation tests compared online and target networks, optimizer, replay arrays and sampling RNG, exploration, counters and selected pools against uninterrupted runs for all four phases. A real SIGINT stopped a separate run at 60 transitions, two episodes and 15 updates with exit code 130. Resuming the saved phase completed its original 1,000 transitions.
- The release passed headless competitive matches, all five human outcomes, full 10,800-tick timeout and contacts just before, exactly at and just beyond the deadline. SHA-256 checks covered both files and configuration. The ZIP passed CRC verification and ran from a clean extracted directory on CPU with Gymnasium, PettingZoo, TensorBoard and CV imports blocked.
- The laptop's **Wayland** display rendered the actual competitive menu, countdown and 120 game frames with the release models on CPU. Frame work averaged **11.01 ms**, with a **14.06 ms p95**. SDL dummy verification also covered solo and spectator. These timings cover simulation, inference, drawing and presentation. Keyboard-to-display latency and human results require physical play.
- Held-out spectator evaluation ran at **755 decisions/s**, approximately one CPU core of process time. Encoding and greedy action selection averaged **0.239 ms** for runner slot 0, **0.204 ms** for slot 1 and **0.207 ms** for the ghost. CPU inference works without a visible GPU. The portable ZIP is **350,594 bytes**.

## Reproduce or operate

```bash
source .ghost/bin/activate
export OUTPUT_DIR=runs/my-club-fair
make train-runner
make train-ghost
make train-adversarial
make train-competitive
make evaluate
make release
make play
```

To reproduce the delivered selection from the retained runs, execute `python -m src.training.pipeline --phase release --config models/release/config.json --output-dir runs/fair-demo --assessment-seed 20261210 --release-dir runs/reproduced-release`.

For the supplied demonstration, use `make play PLAY_DIR=models/release`. The README gives the equivalent Python commands, all-phase invocation, exact resume examples, independent hyperparameter and budget overrides, historical checkpoint selection, spectator controls and TensorBoard command. Local run evidence is under `runs/fair-demo`, `runs/fair-gamma995` and `runs/fair-navigation`. [Operations](../README.md#training-and-release-operations)
