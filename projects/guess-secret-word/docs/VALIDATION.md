# Validation and experiment evidence

This distinguishes checks rerun while preparing this contribution from recorded browser experiments. Model results below describe the tested configuration/device and are not general claims about intelligence or cross-device performance.

## Current contribution checks

On **2026-12-09**, the latest runtime, tests and verification evidence were synchronized from `/Users/mohamedaqlil/Dev/guess-secret-word`. The current command in the [README](../README.md#run-the-automated-checks) was rerun **from this club copy** using **Node.js v20.18.0**: **55 passed, zero failed, zero skipped**. The earlier copy had 50 tests; five scheduler tests now cover one timer per pair, queued stale callbacks, confirmation pause/resume, error recovery and all final-round outcomes. These tests use controlled data/adapters where appropriate; they do not benchmark actual Llama weights.

They cover rank math, exact-match reservation, the fixed vocabulary, independent locking, paired results, wins/draws, duplicate handling, retries and stale-result cancellation, Friendly information filtering, ten-round boundaries, and vocabulary filtering. Some tests intentionally cover the retired Llama adapter. In particular, a test named “missing WebGPU” refers to that historical adapter, not a current game requirement.

## Automatic Friendly startup and round evidence

These are retained **source-development Chrome observations**, not new browser qualification of the synchronized club path. The source’s clean `dist/index.html` immediately showed progress, reached Ready automatically in Friendly, enabled/focused the input and locked a real hidden agent guess without setup controls.

- [`tests/visitor/browser-results.json`](../tests/visitor/browser-results.json) preserves the initial **36 passing assertions**: automatic load failure/Retry, actual MiniLM/search startup, delayed response delivery for human locking, paired reveal, one advancement, input reset/focus, stale timers, reveal, recovery, final-round outcomes and layouts. Measured advancement: **2023.9 ms**; configured delay: 2000 ms.
- [`tests/visitor/final-observations.json`](../tests/visitor/final-observations.json) is a labeled observation summary, **not the final raw export**. Native Chrome reported **62 passed / 0 failed**, including repeated layout assertions. The final raw download could not be saved because Chrome’s Save button remained disabled; the initial raw export must not be represented as the final raw run.
- Normal paired play used actual MiniLM and the real search worker. Controlled opponent words and nine seeded prior rows arranged human-win, AI-win, draw and no-winner outcomes on round ten. These are lifecycle checks, not search quality measurements. Loading/inference errors were injected for recovery checks. No test hook, controlled target or scripted opponent ships in `dist`.
- Desktop checks passed without page scrolling at **1366 × 768** and **1366 × 625**. Final-screen crowding was found and fixed: the hidden-guess placeholder disappears after reveal and final messages no longer consume history space. Both histories remain visible and internally scrollable at the final boundaries.
- The initial saved run passed **390 × 844** emulation. Final responsive checks reported a **697 × 319 document viewport**, although the device toolbar was set to 390 × 844. Stacking/readable controls passed at that reported size; physical phones and the final exact 390 × 844 layout after the history-space fix were not independently reverified. Native keyboard typing/Enter produced paired feedback and an empty focused input in round two before the final history-space-only fix.

Current isolated browser procedure, from the project directory:

```sh
node tests/visitor/prepare.cjs
```

Open its printed temporary URL in Chrome; click **Run checks**, then **Layout** at the measured viewport. It copies current `dist/` and adds test controls only in that temporary copy. The first loading failure is deliberately simulated; Retry loads real resources. Unit tests were rerun in the synchronized club copy; the browser evidence above was imported from source development. Cold downloads, physical devices, other browsers and screen readers were not remeasured during synchronization.

## Earlier recorded Chrome UI checks

These are retained observations from development, not browser sessions rerun just for the documentation/package change:

| Area | Recorded evidence | What it establishes |
|---|---|---|
| Word-bank feature | [`tests/vocabulary/browser-results.json`](../tests/vocabulary/browser-results.json) | 26 assertions with actual MiniLM and the real search agent in a temporary test copy; selection versus submission, pre-load draft, duplicates, locks, restart, keyboard operation, and layout |
| Friendly flow | [`tests/friendly/friendly-game-checks.json`](../tests/friendly/friendly-game-checks.json) | 21 checks of real-agent flows, including exact outcomes, paired feedback, reset, and recovery |
| Challenge regression | [`tests/friendly/challenge-game-checks.json`](../tests/friendly/challenge-game-checks.json) | 19 checks preserving Challenge behavior |
| Original integrated search flow | [`tests/search-prototype/search-game-checks-final.json`](../tests/search-prototype/search-game-checks-final.json) | Real-worker game checks, including worker termination/reload while preserving the human lock |
| Round-ten boundaries | [`tests/round-limit/browser-results.json`](../tests/round-limit/browser-results.json) | 352 boundary assertions across eight matches: four outcomes × two modes, with controlled AI responses and actual MiniLM scoring |

The round-limit cases deliberately script responses so a human win, AI win, draw, or no-winner result occurs on exactly round 10. They establish state/UI behavior, not search quality. Production `dist/` contains no test hooks or controlled targets.

Desktop 1579 × 959 and emulated 390 × 844 layouts were checked during the word-bank milestone. Physical mobile inference, screen readers, and other browser families were not qualified. Automated/emulated checks do not establish visitor enjoyment; the contributor also reported local playtesting satisfactory.

### Historical browser harnesses

Earlier milestone preparers (`tests/vocabulary/prepare.cjs`, `tests/friendly/prepare-game.cjs`, `tests/search-prototype/prepare-game.cjs`, `tests/round-limit/prepare.cjs`) and evidence are retained as historical material. Several expect the former start/mode/next-round controls; use `tests/visitor/prepare.cjs` for the current visitor UI. The independent algorithm evaluators below remain separate from interface checks.

## Friendly versus Challenge search evaluation

The current real scorer/search-worker comparison is in [`tests/friendly/friendly-evaluation.json`](../tests/friendly/friendly-evaluation.json), with [`summary.json`](../tests/friendly/summary.json) and the evaluator source alongside it.

Protocol: all 20 configured targets, up to ten official rounds. Friendly uses the same 20 seeded distinct openings for every target: 400 solo trials and 400 trials with an additional independently generated random-human clue per round. Challenge uses its deterministic opener: 20 solo and 20 paired trials. Human feedback is randomly generated by the evaluator, **not supplied by real visitors**. The opening schedule and human random stream are reused across targets, so the match count is not an independent human-participant sample.

| Condition | Matches | Median rounds | Solved by round 2 | Failures |
|---|---:|---:|---:|---:|
| Challenge solo | 20 | 2 | 14/20 (70%) | 0 |
| Friendly solo | 400 | 5 | 6/400 (1.5%) | 0 |
| Challenge + random-human clues | 20 | 2 | 20/20 (100%) | 0 |
| Friendly + random-human clues | 400 | 4 | 34/400 (8.5%) | 0 |

The AI won all these seeded trials within budget. No duplicate/invalid guesses or technical failures were recorded. Friendly solo matches ended in 1–7 rounds; paired matches in 1–6. Faster completion with an extra random-human clue is consistent with receiving more information, not with a private scoring shortcut.

The replay audit covered **3,661 decision payloads**: no exact-rank fields or derived exact-closeness sorting in Friendly; opening schedules independent of the selected target. Evaluator logs contain true ranks for analysis, but those evaluator records are not passed to the opponent.

Recorded Friendly decision latency, including messaging/validation but excluding official scoring: median **0.4 ms**, maximum **27.2 ms** solo; median **0.3 ms**, maximum **9.9 ms** paired. Sub-millisecond values are constrained by browser timer resolution. These are warm measurements on one device, not a mobile or cold-load guarantee.

To rerun the real-browser evaluator, serve the project root rather than only `dist/`:

```sh
python3 -m http.server 8081 --bind 127.0.0.1
```

Open **http://localhost:8081/tests/friendly/** and run its comparison. Save its download if you want new raw evidence. The following command recomputes/audits the **checked-in** raw result; it does not silently replace it with a new browser run:

```sh
node tests/friendly/summarize.cjs
```

## Earlier exact-rank search comparison

[`tests/search-prototype/search-evaluation.json`](../tests/search-prototype/search-evaluation.json) records the separate original Challenge-style prototype. Ten targets × three opening conditions gave **30/30 search wins within 2–3 guesses**, versus **12/600 random-baseline wins** within ten. A public-pool coverage run solved **296/296** candidate-secret worlds within three guesses, with no duplicate, invalid, or technical failures.

This is strong performance on a small deterministic public model, not evidence of unrestricted vocabulary reasoning. The uniform random baseline draws without replacement from the same public pool; it is not representative of human semantic strategy. Reusing seeded streams also limits statistical interpretation.

The associated audit checked **749 decision payloads**. A feedback probe with the same public word `sea` changed the next decision from `boat` to `coffee` when its rank changed from #2 to #201. That demonstrates feedback sensitivity, not human-like understanding.

Reproduce using **http://localhost:8081/tests/search-prototype/**, or recompute the existing raw summary:

```sh
node tests/search-prototype/summarize.cjs
```

## Retired Llama qualification

The final bounded comparison is preserved in [`tests/model-evaluation/bounded-llama-comparison.json`](../tests/model-evaluation/bounded-llama-comparison.json), [`bounded-llama-summary.json`](../tests/model-evaluation/bounded-llama-summary.json), and [`DIAGNOSIS.md`](../tests/model-evaluation/DIAGNOSIS.md). The synchronized source includes `bounded-llama-partial.json`, a byte-identical duplicate of the complete export. It is retained as source evidence, not another trial or independent measurement.

Both models used WebLLM **0.2.80**, q4f32_1 weights, a 4,096-token context, temperature 0.4, top-p 0.9, seed 42, max 16 output tokens, and at most three attempts per turn. Five targets were tested with fresh request contexts and public completed ranks/rejection reasons. No rejected candidate was officially scored.

| Measured result | Corrected Llama 3.2 1B | Llama 3.2 3B |
|---|---:|---:|
| Reached ten accepted guesses or an exact win | 0/5 | 4/5 |
| Stopped by validation/retry exhaustion | 5/5 | 1/5 |
| Exact wins | 0 | 0 |
| Duplicate outputs | 28/54 (51.9%) | 20/69 (29.0%) |
| Invalid-format outputs | 6/54 (11.1%) | 0/69 |
| Median accepted-turn latency | 816 ms | 1,324 ms |
| Slowest accepted turn | 2,430 ms | 6,700 ms |
| Engine/loading failures | 0 | 0 |

Accepted-turn timings include retries and validation, exclude MiniLM scoring. The 1B bicycle trial accepted several single letters under the existing syntax validator; acceptance is not evidence of useful word selection. All **123 requests** passed the public-message audit. The configurations did not qualify for reliable event play; these findings do not establish that every Llama configuration would fail.

### Historical Llama loading costs

| Measurement | 1B | 3B |
|---|---:|---:|
| Cold model initialization | 170.51 s in the earlier qualification | 351.40 s |
| Cached initialization in a new worker, same page | 1.73 s / 1.39 s in the comparison | 9.77 s |
| Runtime-reported parameter volume | 664 MB | 1,724 MB |

Both ran on the tested Apple Metal WebGPU adapter. Runtime progress MB are not measured HTTP wire bytes. Peak memory was not measured. Cached fresh-worker initialization is not cached page navigation. **These are retired Llama costs, not the current MiniLM-only game download size.**

Recompute the existing comparison summary/audit with:

```sh
node tests/model-evaluation/summarize-comparison.cjs
```

The historical real-model browser harness is **http://localhost:8081/tests/model-evaluation/comparison.html**. Running it is optional and downloads large Llama models; it requires WebGPU and appropriate hardware. It is not required to run or validate the current game's UI. Earlier single-player and simulated-LLM fixture files are retained as historical material and are not the current game qualification procedure.

## Production deployment — 2026-12-09

**Live game:** [https://1337-ai-guess-secret-word.pages.dev/](https://1337-ai-guess-secret-word.pages.dev/)

Cloudflare Pages Direct Upload published source commit [`df16fb0d904e970f1a0e7b5da5827e63c0ce2d3a`](https://github.com/1337-Artificial-Intelligence/1337-ai-arcade/commit/df16fb0d904e970f1a0e7b5da5827e63c0ce2d3a). Deployment ID: `89a7d243-b11d-40d6-b5af-76444c001399`; version URL: [89a7d243.1337-ai-guess-secret-word.pages.dev](https://89a7d243.1337-ai-guess-secret-word.pages.dev/). The dashboard confirmed **Success** and 13/13 uploaded files. This replaces the earlier single-player production deployment.

The ZIP was assembled directly from the committed runtime files, with root-level HTML/CSS/JS assets and `reference.html`. It includes `advance.js` and excludes tests, raw benchmark logs, retired Llama adapters, and model weights. No build, GitHub automation, new backend, or paid inference service was added. GitHub commits and pushes remain the contributor's responsibility.

### Checks performed on the public production URL

Chrome opened the HTTPS game and automatically displayed model progress, reached Ready, enabled input, and locked the real search agent's guess without a start click. The 296-word panel was visible. Searching `keyboard` produced one match; selecting it filled the input without submitting. The current AI word remained hidden until the human locked a guess.

A normal, uncontrolled Friendly match then completed with actual MiniLM scoring and the real search worker:

| Round | Human guess / feedback | AI guess / feedback |
|---|---|---|
| 1 | keyboard / #81+ | fire / #31–80 |
| 2 | ocean / #81+ | animal / #2–10 |
| 3 | forest / #31–80 | tiger / #11–30 |
| 4 | music / #81+ | elephant / #1 |

Both words were revealed together, and non-final rounds advanced automatically without a Next round button. The input cleared and regained focus; previous feedback remained in the histories. The secret was revealed as **elephant** at the real AI win. The finish screen remained visible until **Play again** was clicked. After reset completed, the page showed round 1, both histories were empty, and the input was empty, enabled, and focused. No Chrome console errors were recorded during these checks.

The observed document viewport was **1800 × 986**, with matching document scroll width/height and no page overflow. This hosted check did not repeat every 55-unit-test or 62-development-browser assertion, simulate round-ten outcomes, or qualify physical mobile devices. Initial hosted model loading was not timed as a cold-cache benchmark. A separate non-browser HTTP checksum attempt returned 403; live per-file byte/hash parity was therefore not independently established through that route. The archive's committed-file provenance and the public browser behavior were verified separately.

## Remaining limits

Current cold MiniLM downloads and exact transfer bytes have not been remeasured for this source contribution. Model/cache behavior across browsers and eviction, real network/storage failures, physical mobile performance, screen-reader accessibility, and broader human win/enjoyment rates remain unqualified. Library/model changes may alter embeddings; the benchmark record applies to the stated configuration. The production deployment above has a limited hosted smoke check, not a new cross-device qualification.
