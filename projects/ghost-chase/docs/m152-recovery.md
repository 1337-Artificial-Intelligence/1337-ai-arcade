# M15.2 event recovery

Run `make event` from the project directory for the Hard human-versus-learned-competitor game with a learned ghost. `make fallback` keeps the learned competitor and switches to the scripted pursuit controller. `make event EXTRA=--scripted` uses both scripted controllers. The menu offers 60, 120 and 180 seconds. All measurements below use simulation time unless labeled wall time.

## Release evidence

The selected competitor is the 50k-demonstration V6 behavior clone. The ghost started from 50k demonstrations and received three corrective passes of 75k, 120k and 100k decisions. Both inference policies choose their own vertical actions. The ghost also uses the production horizontal pursuit physics. Selection locked these two policies on validation before the final map split.

| Hard 180-second solo matchup, 24 held-out maps | Mean duration | Median duration | Captures | Physical escapes | Runner hits/min | Runner apples/min |
|---|---:|---:|---:|---:|---:|---:|
| Archived runner vs scripted ghost | 3.79 s | 3.64 s | 24 | 0 | 25.07 | 3.96 |
| Release runner vs scripted ghost | 52.95 s | 38.49 s | 24 | 0 | 0.09 | 29.70 |
| Scripted runner vs scripted ghost | 54.18 s | 38.49 s | 24 | 0 | 0.00 | 30.09 |
| Scripted runner vs archived ghost | 180.00 s | 180.00 s | 0 | 24 | 0.00 | 29.06 |
| Scripted runner vs release ghost | 83.82 s | 74.41 s | 24 | 0 | 0.00 | 29.92 |

The release runner survived longer than the archived runner on all 24 paired maps. The mean gain was 49.16 seconds, with a paired-map 95% percentile bootstrap interval of 32.70–68.56 seconds (10,000 resamples, seed 42). The earlier 24-map validation medians were 3.58 seconds for production, 6.92 for the recovered runner, 50.26 for script and 50.29 for the release runner. The supplied 4.10-second recovered median was not reproduced on this specific panel. In 48 varied gate starts without pursuit the runner entered 48 times. Against weak pursuit at 180 seconds it physically escaped on four of eight independent test maps. Against moderate pursuit it escaped on zero of eight. Solo escape against full-strength pursuit remains the principal missing runner skill.

| Competitor / ghost in three-entity play | Matches | Mean / median duration | Any capture | Candidate captured | Candidate escaped |
|---|---:|---:|---:|---:|---:|
| Learned / learned, event default | 48 | 94.41 / 90.55 s | 29.2% | 10.4% | 70.8% |
| Learned / scripted, hybrid fallback | 48 | 93.78 / 90.29 s | 33.3% | 14.6% | 66.7% |
| Scripted / learned | 48 | 91.82 / 90.00 s | 25.0% | 12.5% | 75.0% |
| Scripted / scripted | 48 | 91.83 / 90.00 s | 25.0% | 12.5% | 75.0% |

On the first four validation maps, matched across both slots and all three durations, the archived learned competitor was captured in 24/24 games against its archived ghost and a scripted human proxy. The new learned competitor was captured in 2/24 and escaped in 21/24 with its learned ghost. Median match duration increased from 16.40 to 120.23 seconds on that panel.

Each held-out row reuses the same eight maps at three durations and swaps the two runner slots. A scripted proxy occupied the human slot. With the event pair the per-duration medians were 60, 120 and 180 seconds and there were no simultaneous-capture draws or candidate escape expiries. The default candidate entered the door in 34/48 games. Human input latency, perceived difficulty and enjoyment still require participants. In a separate 60-second validation panel a random proxy produced a median of only 3.12 seconds with the learned ghost. A skilled obstacle-aware proxy produced 59.35 seconds. Beginners may experience very short rounds.

### Bounded learning experiments

| Runner experiment | Training decisions | Full-pursuit median | Hits/min | Return / discounted return | Mean calibration error |
|---|---:|---:|---:|---:|---:|
| V5 supervised clone | 50k | 3.56 s | 15.10 | −19.87 / −14.33 | +17.27 |
| V6 network with geometry masked | 50k | 3.56 s | 13.50 | −19.75 / −14.36 | +17.23 |
| V6 clone with geometry | 50k | 50.79 s | 0.97 | +4.62 / +3.65 | +3.23 |
| Interleaved teacher classification and DQN | 25k | 4.35 s | 13.70 | −19.84 / −14.25 | +18.59 |
| V6 clone + DQN, baseline | 25k | 4.81 s | 12.37 | −18.86 / −12.32 | +16.01 |
| Same start, alternative reward bundle | 25k | 11.14 s | 2.26 | −14.45 / −4.58 | +10.87 |
| Same start, gamma .997 | 25k | 3.93 s | 14.89 | −18.93 / −14.76 | +17.45 |

The masked/full V6 comparison used identical demonstration worlds, model width and optimization budget, including 5k disjoint validation decisions. The V5 row used 180-second matches, the masked/full V6 rows used eight 60-second matches, and the DQN rows used six 60-second matches. All rows had zero physical escapes against full pursuit. Return scales depend on the reward settings. Cloning produces scaled classification scores, so initial Q calibration has a different interpretation from a fitted return estimate. V6 runner corrective training improved some navigation metrics but its weak-pursuit escape rate fell from 4/8 to 3/8. Selection retained the original clone. The selected runner used no supervised updates during arena evaluation. The CSV contains scenario-specific results, seed ranges, initializations, available gradient measurements, throughput and local raw evidence paths. Blank cells indicate an unmeasured or inapplicable statistic.

The ghost's full-script validation capture rates across 60/120/180 seconds rose to 100%/100%/100% after the focused corrective pass (eight maps per duration). Its capture medians were 56.69/89.54/82.82 seconds. Against the obstacle-only and frozen V6 runners it also captured all 24 per opponent. Even after that improvement the independent scripted ghost had a shorter capture median on held-out solo maps. Match rows include target switches, overtakes, reverse ticks, recovery intervals and ghost apple events.

The production skill run exercised all six runner stages in 75,431 transitions. Every stage preserved the supervised incumbent. The R3 run used the original approach reset. The subsequently added locked, boosted and late/slowed starts were verified separately. The legacy full-DQN runner checkpoints remain unsuitable as event defaults. Further RL training is unnecessary for deployment. Improving independent escapes and measuring human balance remain open.

The independent ghost ran 13,936 G3 and 15,100 G4 transitions and kept its corrective clone. The adversarial round ran 12,521 runner and 12,622 ghost transitions and retained both incumbents. Competitive runner training stopped at 12,578 transitions with its navigation, gate and independent survival checks passing. The competitive ghost completed its 25,000-transition budget after an exact checkpoint resume. Against two learned runners the selected ghost captured in 12.5% of validation games and recorded zero captures before door appearance, while its separate scripted-runner solo capture rate was 100%. Strict progression ended with `unmastered`. The selected weight identities in both competitive role reports match the packaged pair. The event uses those independently verified incumbents. Competitive ghost mastery and human playtesting are outstanding.

### Performance and verification

The bounded DQN runs used four CPU training threads. The three 25k runner fine-tunes measured 825–920 rollout decisions/s including optimization, episode handling and sampled diagnostics. The independent skill stages measured 899–1,622/s. A short 6k-decision benchmark with overlapping workloads measured 957 and 995/s with detailed logs suppressed, and 954 and 756/s with full diagnostics. The corresponding means imply about 12% overhead under those conditions. Baseline V5 samples ranged from 807 to 1,046/s. Shared CPU load limits the precision of this estimate. The original 1,400–1,500/s figure describes a different workload.

The original tree had 889 passing CPU tests and two failures caused by the missing V4 release fixtures. The final host run passed 905/905 tests with the RTX visible in 124.23 seconds. The updated test suite exercises the actual override/replay sequence, external truncation, fractional terminal time, V5 migration, V4 migration, clipped gradients, imitation transfer, fixed-map mastery, runtime role combinations, interruption/resume and release reload. The V4 migration tolerance on CUDA is 0.00002 absolute following a measured 0.0000119 difference on one value when the padded input changed the GPU matrix kernel. The original first-layer columns, zero appended weights and exact greedy-action agreement are still asserted. The release manifest records graphical and terminal-outcome checks. A fresh extraction passed ZIP integrity, policy/config hash verification, and 12 headless graphical launches covering all controller combinations at 60/120/180 seconds. Every archived Python source file matched the workspace. The archive SHA-256 is `a7ce1354d13df59c39d06ffe3810db80d46a6e96199db1405e4fbe467171d850`. Human playtesting remains pending.

## Findings

| Classification | Evidence and consequence |
|---|---|
| Confirmed evaluation defect | The old runner rank led with competitive wins. A rival's early capture paid +20 and could certify a runner in seconds. `match_evaluation.summarize` also divided personal apple/hit counts by whole-match duration after individual entry. It now uses personal active seconds, records personal capture and escape separately and measures normalized survival. Strict training checks retained independent skills. |
| Confirmed timing defect | A capture at fraction zero of a tick advanced the stored integer tick and earned survival/time reward through its end. `calculate_reward_breakdowns` now uses the physical contact instant. Maximum error was less than one tick of time reward. This cannot explain thousand-point value errors. |
| Confirmed value overestimation | In the stability run's 500,000-entry replay, 44,039 states showed a door. On a deterministic 10,000-state sample, executed Q averaged 1,944.76 in those states and −7.73 in the field. The corresponding full-buffer mean immediate rewards were −0.348 and −0.160. Every sampled door-state greedy value exceeded 140. No sampled field-state value did. |
| Confirmed calibration failure | On eight standard 180-second validation starts the last stability runner's mean trajectory Q-minus-return was +9.83. On eight gate starts under pursuit it was +1,699.69, with eight captures. With 15% exploratory actions the gate-pursuit gap was +1,696.36. The recovered earlier checkpoint already had a +1,432.92 gap there. This is a training-distribution problem as well as a rollout problem; gate states were present in replay. |
| Supported mechanism | Bootstrapped targets propagate excessive values. In paired 25k warm starts from the same unstable weights, projection onto the conservative return ceiling cut gate-pursuit error from +1,778.47 to +91.15. Full-match median survival went from 8.43 to 7.72 seconds. The experiment identifies amplification and a diagnostic intervention. Which updates first created the bias remains unresolved. Projection is opt-in. |
| Confirmed representation limitation | Truncating the teacher's structured view to the V5 wall/apple slots changed **zero** runner labels in 50,000 training and 5,000 validation decisions. Despite that coverage, a V5 clone agreed on 90.86% of validation actions and survived 3.56 seconds median in eight autonomous 180-second matches. Removing the geometry channels from the same width V6 model produced 91.48% agreement and 3.56 seconds on the 60-second panel. V6 reached 99.50% and 50.79 seconds on that same panel. Raw wall rectangles made small steering corrections hard to learn. Broader aliasing outside these samples remains possible. |
| Confirmed optimization limitation | All three 25k runner fine-tunes from the V6 clone selected their starting weights. Final learner medians on six 60-second validation maps were 4.81 seconds for original rewards, 11.14 for the proposed reward bundle and 3.93 for gamma .997. Small gradient norms did not preserve gameplay. The 25k legacy interleaved CE/DQN run selected a runner with 4.35 seconds median survival. Its state distribution and supervision budget differ from offline cloning. This comparison does not isolate optimizer interference. |
| Rejected explanations on tested paths | The trainer writes the actual teacher-overridden action between the pre-action and resulting observation. Replay copies arrays, samples uniformly without replacement, and restores its generator. Double DQN chooses with online weights, evaluates with a separate frozen target, gathers one value per row, masks genuine terminals and bootstraps external cuts from the final observation. Huber loss, Adam ownership, gradient clearing/clipping and hard target sync were exercised. No evidence implicated duplicate pickups, repeated terminal rewards or a reset observation in the instability. |
| Confirmed distribution limitation | Ghost agreement obscured closed-loop misses. The initial V6 ghost allowed 8/8 physical escapes against a scripted runner at 180 seconds. Corrective data from the ghost's own visited states and a final pass focusing on scripted pursuit improved actual capture. Scripted steering probabilities change decisions, with no guaranteed difficulty ordering on individual maps. Two-runner matches remain appreciably easier for competent runners than the solo pursuit benchmark. |

### Reward and transition audit

The environment applies swept contacts once per tick. Collected apples retire, each runner tracks previously penalized wall IDs, and the decision wrapper sums chronological tick events exactly once. It saves an individual escape observation and reward at entry, retires that runner, and continues the other entities' held actions. Capture ends the match. Both runners drawing on simultaneous capture receive the draw reward, while the ghost receives one capture bonus. Physical entry, expiry and the optional survival-only timeout have distinct terminal results. An external decision limit is a truncation. Reset occurs after the stored transition. Tests cover coincident capture/entry, pursuit reversal, cutoff and retirement.

With production rewards, an upper bound from any ordinary runner state is **139.51** at gamma .995. Per decision the positive time-plus-distance allowance is at most .26, contributing 52 discounted. One terminal bonus contributes at most 20. Adjacent section apple centers are at least 210 units apart. Six decisions at maximum speed cover at most 150 units, and the swept pickup diameter adds 52. Each such block can reach at most one section with two apples. Giving both at the beginning of every block adds at most 2/(1−.995⁶). In a clear gate approach with no remaining apples the bound falls to 72. These deliberately generous bounds ignore capture risk and obstacle penalties. The 180-second terminal discount is .995²⁷⁰⁰ ≈ 0.00000133. Horizontal exit shaping is disabled. Waiting earns .01 per decision plus clipped separation change. Reversals and closed separation cycles can affect discounted shaping, but measured returns and the bound rule out farming thousands of points. Dedicated vertical alignment and gate-entry training succeeded without a new shaping bonus.

### What changed

- `src/environment/passages.py` shares physical clearance intervals with `src/game_modes/controllers.py`. `observations.py` keeps the first 102 V5 values and appends 49 V6 features. Two forward sections describe time to contact and up to three passages ordered by distance, with near-sensitive boundary/center offsets, reachable margin and apple offsets. The tail measures door-band alignment, projected interception and target separation. No inference feature contains a teacher action.
- `environment.py` and `multi_agent_wrapper.py` support seeded training-only gate variants including a locked wall, boost and late approach under penalty. Ordinary world generation, steering, difficulty, capture and door rules retain their previous behavior. `rewards.py` fixes fractional time and computes a general discounted ceiling.
- `src/agents/dqn.py` retains Double DQN. It samples optimizer distributions and supports the optional bound. `policies.py` zero-pads compatible V4/V5 input weights. Migration discards replay, Adam and target state. Warm starts synchronize targets and create fresh Adam state by default. Old exact resumes require the old code/schema. Both CPU and GPU migration tests check identical greedy actions.
- `imitation.py` trains supervised logits with its own optimizer on seed-disjoint trajectories, including perturbed actions and gate states. Corrective passes label states visited by the frozen student. A positive rescaling of the final layer preserves the greedy actions and initializes small values. These initial action scores have no return-calibration guarantee. All measured rollouts use autonomous actions.
- `fair_trainer.py`, `runner_env.py`, `experiment.py`, `pipeline.py` and `match_evaluation.py` implement skill budgets, gates, retained-skill panels and role-specific reporting in the existing trainer. `diagnostics.py` compares executed-action Q with full Monte Carlo returns. The calibration bias averages over states within each trajectory, then over maps. It is policy-conditional, with separate greedy and exploratory continuations. It does not estimate the optimal action value from one rollout.
- Optimization output includes sampled per-action values, targets, TD errors, online/target disagreement, parameter norm, replay rewards, learning rate, and rolling losses, pre-clip norms and clipping fraction. Nonfinite gradients stop optimization. Episode output includes actions, actual exploration, teacher overrides, discounted and raw rewards, components, separation, arrival, escape, events and terminal reason. JSONL retains strings and full records alongside TensorBoard scalars. Cumulative training summaries remain available.
- `src/main.py`, `human_playing.py`, `graphics_engine.py`, `release.py` and Make targets support the four labeled controller combinations, packaged defaults, a scripted human proxy in competitive assessments and graphical verification. No training module or old experiment was removed. The smoke and survival-only profiles remain available.

## Reproducible production profile

`configs/club-fair.toml` sets Hard, CPU/4, three duration probabilities .25/.25/.50, gamma .995/.99 and unchanged production reward magnitudes. Runner Adam uses .0001, batch 256 and target sync every 5,000 decisions. Ghost Adam uses .0003, batch 128 and sync every 1,000. Both use gradient clip 10, replay 50k, warmup 5k and an update every four decisions. Each block starts epsilon at .10, decays to .05 over 20k decisions and resets replay and optimizer. Validation uses eight maps starting at 1073741866. Selection retains the incumbent when updates regress. Sampling cadence is 128 optimizer updates, with a 256-update rolling window. Set `training.diagnostic_interval=0` to disable detailed samples and increase `training.episode_log_interval` to sample episodes less frequently.

| Stage | Budget ceiling | Training and gate |
|---|---:|---|
| R1 | 25k | 30 seconds, no pursuit or apples, time/timeout reward zero. At most 5 hits/min. |
| R2 | 25k | 30 seconds, normal apples, no pursuit. At least 20 apples/min and at most 5 hits/min. |
| R3 | 25k | Final approach, no pursuit. At least 95% physical entry. Eight validation maps require 8/8. Separate varied-gate check achieved 48/48 on validation. |
| R4 | 25k | Scripted ghost steers with probability .25. At least 40% physical escapes on the 60-second validation panel. |
| R5 | 25k | Episode mixture of .25/.5/1 scripted steering. Moderate validation requires mean normalized survival ≥.70. R5–R6 can also sample supplied frozen ghosts with probability .25. |
| R6 | 25k | Hard gameplay, full pursuit. Each duration requires ≥40 seconds median survival, ≥20 apples/min and ≤5 hits/min. Earlier gates must continue to pass. This gate measures full-pursuit survival and navigation. Full-pursuit physical escapes are reported separately. |
| G3, G4 | 25k each | G3 samples obstacle-only and full scripted runners. G4 samples frozen runner pools and also validates against the full script. For each validation opponent and duration require ≥60% captures and ≥25% captures before the door appears. |
| Adversarial, competitive | One round each, 25k per role | Independent preflight checks runner skills and ghost pursuit. Alternate one learner with frozen opponents. Opponent draws allocate .25 to script, .25 to history and the remainder to the current champion when available. Competitive promotion also checks the fixed scripted competitor and scripted ghost. |

A stage validates every 12,500 decisions at episode boundaries and at its budget. Strict progression stops on an unmet gate. A phase writes `latest.pt`, `resolved.json`, `summary.json`, `metrics/`, and role-specific `best.pt` and `last-training.pt`; independent runner stages also export `stages/R*/best.pt`. Exact resume restores replay, optimizer, RNG and exploration. SIGINT waits for the current episode boundary. World seeds for training are below 2³⁰, validation occupies the next interval, and final tests use the third. Release assessment used base seed 1522026. Swapped slots and durations on the same maps are repeated measurements.

## Command reference

Run once from `projects/ghost-chase` in a fresh shell. Choose a fresh output path for each new experiment. The event commands use the verified bundle in this workspace.

```bash
make setup
P=.ghost/bin/python
CFG=configs/club-fair.toml
OUT=runs/m152-next
EVENT=models/event-m152
make test
make smoke

# Fixed-map calibration and stratified replay inspection
$P -m src.training.diagnostics --config "$CFG" --role runner --checkpoint runs/runner-stability-v2/runner/runner/last-training.pt --replay --output "$OUT/calibration.json"
# Run this monitor in its own terminal.
$P -m tensorboard.main --logdir "$OUT"

# Fresh supervised initialization. Teacher labels are used only during supervised training.
$P -m src.training.imitation --config "$CFG" --role runner --output-dir "$OUT/clone-runner" --steps 50000
$P -m src.training.imitation --config "$CFG" --role ghost --output-dir "$OUT/clone-ghost" --steps 50000
$P -m src.training.imitation --config "$CFG" --role ghost --behavior-checkpoint "$OUT/clone-ghost/ghost.pt" --steps 75000 --recovery 0.05 --output-dir "$OUT/ghost-correction1"
$P -m src.training.imitation --config "$CFG" --role ghost --behavior-checkpoint "$OUT/ghost-correction1/ghost.pt" --steps 120000 --recovery 0.05 --output-dir "$OUT/ghost-correction2"
$P -m src.training.imitation --config "$CFG" --role ghost --behavior-checkpoint "$OUT/ghost-correction2/ghost.pt" --runner-opponent scripted --steps 100000 --recovery 0.05 --output-dir "$OUT/ghost-pursuit"

# Fresh production pipeline with supervised initializations
$P -m src.training.pipeline --config "$CFG" --phase all --runner-weights "$OUT/clone-runner/runner.pt" --ghost-weights "$OUT/ghost-pursuit/ghost.pt" --output-dir "$OUT/production"

# Independent phases, exact phase resume (after Ctrl-C), and a fresh warm-start run
$P -m src.training.pipeline --config "$CFG" --phase runner --runner-weights "$EVENT/runner.pt" --output-dir "$OUT/runner-only"
$P -m src.training.pipeline --config "$CFG" --phase ghost --runner-weights "$EVENT/runner.pt" --ghost-weights "$EVENT/ghost.pt" --output-dir "$OUT/ghost-only"
$P -m src.training.pipeline --phase runner --resume "$OUT/runner-only/runner/latest.pt"
$P -m src.training.pipeline --config "$CFG" --phase runner --runner-weights "$OUT/runner-only/runner/runner/best.pt" --set runner.learning_rate=0.00005 --output-dir "$OUT/warm"

# Autonomous solo and slot-swapped three-entity evaluation across all selectable durations
$P -m src.training.pipeline --config "$CFG" --phase evaluate --match-runner "$EVENT/runner.pt" --match-ghost scripted --episodes 8 --seed 1522026 --split test --output-dir "$OUT/solo"
$P -m src.training.pipeline --config "$CFG" --phase evaluate --match-runner "$EVENT/runner.pt" --competitor scripted --match-ghost "$EVENT/ghost.pt" --episodes 8 --seed 1522026 --split test --output-dir "$OUT/competitive"

# Spectator, human competitive, hybrid fallback, fully scripted fallback
make spectate PLAY_DIR="$EVENT"
make event
make fallback
make event EXTRA=--scripted
make event EXTRA="--runner-controller scripted --ghost-controller learned"

# Package selected policies into a new destination, with independent final maps
$P -m src.training.pipeline --config "$CFG" --phase release --runner-weights "$EVENT/runner.pt" --ghost-weights "$EVENT/ghost.pt" --output-dir "$OUT/package" --release-dir "$OUT/package/release" --assessment-seed 1522026
```

## Preservation

Initial HEAD was `f77f2616c3f85c6210b7fcde1f627e34c2c0e1c0` on `feature/ghost-chase`. The working tree already contained Makefile and production-profile edits and deletions of three profiles, older reports and both tracked releases. The previous club-fair weights were read from `/home/ksohail/ghost-chase-backups/pre-production.m6KFFP/runs/club-fair/release`. Files under that backup and the original experiment directories were left in place. The two missing V4 test assets and their manifest were copied byte-for-byte from HEAD to `tests/fixtures/release-survival-m15/` so regression tests can run without reversing the existing deletions. The initial status, resolved source profile, configuration diff and checkpoint inventory are under `runs/m152/initial*`. The new bundle has a separate destination. No commit or push was made.
