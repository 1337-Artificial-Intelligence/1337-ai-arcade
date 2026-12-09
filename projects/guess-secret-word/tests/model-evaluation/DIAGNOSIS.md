# Retry diagnosis and frozen comparison

The old real-model run was reproduced in Chrome before changing policy behavior. `retry-diagnosis.json` records all five exact requests, generation settings and raw outputs. `retry-ablation.json` adds controlled probes. These are real Llama outputs, not simulated transport results.

## Observed cause and limits of attribution

- Every request called `engine.resetChat()`, then supplied freshly serialized public history. In round 2 the model actually received `completedRounds: [{round:1,human:null,ai:{word:"cloud",rank:26}}]`, the same best clue, and `doNotRepeat:["cloud"]`. History was not missing.
- The system/user opening messages were followed by raw rejected strings in a JSON `rejectedOutputs` array. The reason shown to the UI/log (`AI repeated its own earlier guess`) was **not** forwarded. The final instruction still said only “Choose your next word using the ranks above.”
- The three round-2 requests were not identical: rejected arrays were `[]`, `["cloud"]`, and `["cloud","cloud"]`. All produced raw `cloud`. Therefore an accidental identical-request replay does not explain the whole loop.
- All used temperature 0.4, top-p 0.9, max_tokens 16, seed 42, context 4096. Two deliberately identical original round-2 probes both returned `cloud`; changing seed to 43 also returned `cloud`. Fixed sampling is reproducible, but this small probe does not establish the fixed seed as the cause.
- With the same completed history and seed 42, appending assistant `cloud` and an explicit user explanation that cloud was already played returned raw `Fence` twice. It was not privately scored. This supports communicating the rejection directly; it does not demonstrate good semantic strategy.
- The original raw opening was `"Cloud"` (surrounding quotation marks included), a formatting rejection under the old validator. That is distinct from the later legal-format duplicate `cloud`.

## Corrections frozen before comparison

Only `dist/ai-policy.js` and `dist/ai-runtime.js` change production behavior. UI, MiniLM configuration, reference vocabulary and scoring remain intact.

1. Retry carries raw rejected output, machine-readable reason code, human-readable reason, and an assistant/user repair exchange. No extra retries (three total attempts).
2. One matching pair of straight or curly quotes may surround an otherwise valid 1–48 letter word. Sentences, multiple words, mixed or nested quotes and punctuation remain invalid. Duplicate validation follows normalization. The attempt log preserves raw text, normalized word, plain/quoted format, and duplicate/invalid-format categories.
3. Generation settings and clean-reset policy remain unchanged. Exact request messages and generation settings are now included in attempt instrumentation.

`baseline-policy.js` and `baseline-runtime.js` preserve the instrumented old behavior for the diagnostic page.

## Bounded comparison protocol

One run per model, sequentially on the same Apple Metal-3 Chrome device: Llama 3.2 1B and Llama 3.2 3B Instruct q4f32_1, pinned WebLLM 0.2.80. The pinned runtime registry and actual load determine device support; registry VRAM is an estimate, not measured device memory.

Targets: ocean, mountain, coffee, bicycle, honey. Bicycle and honey were not used while adjusting the retry prompt. Every target starts with empty completed context; no human clues are supplied. Both models get at most ten **accepted** guesses, with at most three generation attempts per turn. Stop at exact win, ten accepted guesses, or first exhausted/inference failure. Do not rescue a failed match with additional turns.

The benchmark alone knows targets and scoring data. The isolated worker imports only WebLLM and receives rules plus whitelisted completed words/ranks and its rejected raw outputs/reasons. Only accepted guesses are scored. No target-specific oracle, candidate ranking, embeddings or vocabulary are passed.

Completion means win or reaching ten accepted guesses without a failed turn; it does not mean a win. Report inference/load errors separately from validation exhaustion. Duplicate and invalid rates use raw generation count as denominator. Accepted-turn latency includes all retries and validation, excludes scoring. Cold initial load is claimed only with zero matching cache entries; cached initialization is a new worker on the same page, not cached navigation. Progress “MB fetched” is runtime-reported parameter volume, not measured HTTP transfer bytes.

A configuration is not selected unless it passes a preliminary necessary screen: all five matches complete without failure and at least three exact wins. Even a pass on five targets/one seed/device is not sufficient to certify event reliability.

## Completed comparison outcome

The original Chrome tab was recovered without refresh. The full browser export ends with `comparison complete` at 2026-12-08T23:27:20.281Z. The download named `bounded-llama-partial.json` was already complete; `bounded-llama-comparison.json` is its identical canonical copy. `bounded-llama-summary.json` is reproducible with `node tests/model-evaluation/summarize-comparison.cjs`, which audits all 123 request messages against the public-history/rejection policy and fixed generation settings.

- **1B:** 54 raw generations; 20 accepted (5 quoted); 28 duplicates (51.85%); 6 invalid-format echoes (11.11%); all five matches exhausted validation retries; no engine failures and no wins. Accepted-turn median 815.6 ms, slowest 2429.6 ms. Cached initialization 1734.5 ms then 1391.7 ms. Five single letters were accepted under the existing syntactic validator in the bicycle trial; no dictionary-membership claim is made.
- **3B:** loaded successfully on the Apple Metal-3 device. First initialization 351399.0 ms with empty model URL cache; runtime reported 1724 MB fetched, fetch progress 337 seconds; 61 cache entries afterward. New-worker cached initialization 9771.9 ms. 69 raw generations; 49 accepted; 20 duplicates (28.99%); zero invalid-format responses. Four matches reached ten accepted guesses; bicycle exhausted retries after nine. No engine failures or wins. Accepted-turn median 1323.7 ms, slowest 6699.7 ms.
- Best ranks in target order ocean/mountain/coffee/bicycle/honey: **1B 26/71/95/74/137**, **3B 21/31/74/129/71**. 1B bicycle #74 came from `a`; it is a mechanical rank, not evidence of useful guessing.
- Both fail the frozen necessary qualification screen. The 3B improved completion and syntax in this sample, but did not win and still stalled once. No event-ready model is selected and no release-model switch was made.

All values above are real model evidence, separate from simulated UI checks. Exact network bytes, peak memory, physical mobile inference, cached page-navigation startup, wider seeds/targets and full human-vs-real matches were not measured. No commit, push or deployment occurred.
