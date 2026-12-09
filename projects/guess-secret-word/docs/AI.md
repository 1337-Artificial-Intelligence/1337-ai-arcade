# AI, scoring, and information flow

This document describes the checked-in implementation, not a proposed architecture. Start with the [game README](../README.md) for setup and rules. File paths below are relative to this project.

## What makes this an AI opponent?

Two components have separate roles:

1. **MiniLM is a pretrained neural embedding model.** It represents text as numerical vectors. It is reused as an encoder, without project-specific training.
2. **The opponent is a search program.** It uses those public vectors and completed feedback to reason about possible answers and choose its next action.

The current game contains no generative language-model opponent, chat prompt, tool-calling LLM, RAG pipeline, model fine-tuning, or reinforcement-learning policy. A search agent does not need to generate prose to be an AI opponent. Its domain-specific strengths and limitations should be explained accurately to visitors.

## Model and inference configuration

| Setting | Current value |
|---|---|
| Model identifier | `Xenova/all-MiniLM-L6-v2` |
| Upstream model | `sentence-transformers/all-MiniLM-L6-v2` |
| Task | `feature-extraction` |
| Library import | `https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2` |
| Weight format | ONNX; quantized model requested with `quantized: true` |
| Backend | ONNX Runtime Web through Transformers.js, WebAssembly |
| WASM threads | 1 |
| Pooling | `mean` |
| Normalization | `normalize: true` |
| Vector size | 384 |
| Invocation | One individual word per inference call |
| Local model folder | Not used; `allowLocalModels = false` |
| Model caching | `useBrowserCache = true` |

MiniLM is an encoder intended for semantic representations of sentences/short text. This game applies it to individual words. The output is a vector, not a proposed guess or probability of being the answer. Mean pooling combines token representations; normalization scales the resulting vector to unit length. A word may tokenize into multiple subword pieces.

Individual calls are intentional. Earlier quantized-browser experiments observed different embeddings/similarities for individual versus batched inputs. Do not silently batch vocabulary inference and assume the reference table will remain identical. Recheck scoring and regenerate the public vectors when changing the model, pooling, quantization, execution settings, or invocation arrangement.

The library version is pinned. The model identifier is **not pinned to an immutable model-repository revision**, and cache entries are not a cryptographic record of the downloaded weights. Exact reproducibility across future upstream changes is therefore not guaranteed. No claim is made about the bit-width of every operator or exact current network transfer volume.

Primary model references:

- [ONNX/Transformers.js model card](https://huggingface.co/Xenova/all-MiniLM-L6-v2)
- [Original Sentence Transformers model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Transformers.js repository](https://github.com/huggingface/transformers.js)

## From page load to the first round

1. `app.js` immediately shows the game and public word bank, fixes visitor play to Friendly, and automatically loads models. Compact progress is visible; guessing and selection wait until ready. Loading failure exposes Retry without awarding a loss.
2. `scorer.js` dynamically imports Transformers.js and loads MiniLM, downloading missing resources as needed.
3. The scorer restores the 296 public vectors from Cache Storage if their vocabulary/configuration fingerprint and vector shapes are valid. Otherwise it embeds every reference word individually and saves them when browser storage is available.
4. The scorer exports a copy of only the public words, their vectors, and vocabulary version. Extra typed-word cache entries and scorer closures are excluded.
5. `search-runtime.js` creates a Web Worker. `search-core.js` builds predictions for every public word considered as a hypothetical secret.
6. The controller chooses one of the 20 configured secrets, avoiding the previous target on a new match. The scorer privately prepares the actual target's comparison table.
7. The human can type while the worker chooses a word. Friendly starts with a random public word, independent of the secret. Challenge retains its deterministic information-seeking opener in isolated evaluation code; the visitor screen has no mode selector.

The browser download hosts distribute files; they do not receive guesses as an inference API. Loading those files still makes ordinary network requests to the CDN/model hosts.

## Automatic round progression and visitor interface

`advance.js` owns a 2000 ms timer for each completed non-final pair. Pending work is keyed by match identity, epoch and completed-pair count. Repeated renders retain one timer; a cancellation generation rejects already-queued stale callbacks. `app.js` pauses scheduling while loading or a restart/reveal confirmation is open. Advancement clears and focuses the input, retaining both completed histories.

Only the controller’s `result` phase may advance, with no error or match result and fewer than ten completed pairs. Exact outcomes and the ten-round limit are resolved first by the unchanged controller. Restart, reveal, page departure, errors and final states cancel pending work; cancelling confirmation resumes with a fresh full delay. Recovery preserves locked guesses. Neither timers nor inference errors fabricate completed pairs.

This changes presentation/progression, not MiniLM configuration, feedback projection, worker inputs, official scoring or search policy. Technical explanations/diagnostics are absent from the visitor screen and retained here. The word bank still receives only public vocabulary, query text, human completed words and selection availability, never the hidden AI choice or target-derived ordering.

## Official similarity and exact ranks

`ranks.js` computes cosine similarity between vectors:

$$
\operatorname{cos}(u,v)=\frac{u\cdot v}{\|u\|\|v\|}.
$$

The implementation clamps numerical results to −1…1. The normalized vectors make the dot product closely related to cosine, but the code still calculates the denominator. Similarity measures model association; it is not a probability.

For the actual secret, the scorer calculates similarities with the **same fixed 296 words**. The exact secret is reserved at rank 1. Other words are ordered by decreasing cosine; numerical ties use alphabetical order.

For a non-exact guess, rank is **2 plus the number of non-secret reference words placed before that guess** by this ordering. A reference word therefore receives a rank from 2 to 296. An outside-vocabulary typed guess is inserted into this order and can reach 297. Even an identical embedding cannot award a non-exact word rank 1.

Trimming and lowercasing happen before validation and comparison. Only exact normalized string identity wins. No stemming, spell correction, synonym expansion, or approximate-match victory is applied. Validation accepts 1–48 ASCII letters; it is not an English dictionary check.

## Friendly and Challenge feedback

| Internal rank | Friendly feedback | Meaning |
|---|---|---|
| 1 | #1 | Exact match |
| 2–10 | #2–10 | Very close |
| 11–30 | #11–30 | Close |
| 31–80 | #31–80 | Getting warmer |
| 81–297 | #81+ | Keep exploring |

`feedback.js` performs this conversion. The controller creates completed Friendly history with `word` and `range`, not exact `rank`. Both players see those same ranges. Best selection keeps the earliest guess in a tied range; it does not break the tie using an internal exact value. History stays chronological, rather than being secretly sorted by exact closeness.

Challenge sends the exact rank instead. A single exact rank can act as a fingerprint for a hypothetical secret in a small deterministic vocabulary, which explains the frequent two-guess solutions. Range-only feedback preserves more possibilities, usually extending matches in the recorded trials. It does not guarantee equal human and machine ability or prevent early legitimate wins.

## How the search chooses a guess

`PublicSearch` receives all 296 words and their public embeddings. For each word considered as a hypothetical secret, it calculates the predicted rank of every candidate guess using the same cosine/tie rules. This is a **296 × 296 prediction table over all possible public worlds**, built without knowing which world is real.

For each new decision:

1. Read only completed human and AI feedback. Ignore human words outside the public vocabulary, since the worker has no exported vector/prediction row for them.
2. Exclude words the AI has already submitted from future choices.
3. Keep hypothetical secrets consistent with **every usable completed clue**. Friendly compares predicted ranges; Challenge compares exact ranks.
4. For each unused potential guess, partition surviving hypotheses by the feedback it would produce.
5. Prefer the guess minimizing the expected number of unresolved hypotheses, assuming a uniform distribution over surviving public words.

More precisely, if an unanswered feedback bucket contains `n` hypotheses, its contribution to the comparison cost is `n²`. Sum those contributions across all non-winning buckets. A rank-1 branch ends the game and contributes zero remaining search cost. Dividing this sum by the surviving-hypothesis count gives the expected unresolved count; the divisor is the same for all guesses, so the implementation compares the sums directly.

On equal cost, prefer a word that is itself a surviving possible answer, then alphabetical order. The Friendly opening is an explicit exception: a fresh random public word is used on the first turn. The target is not involved in that choice. No submitted word is secretly discarded because its official score is poor.

There is no learned opponent policy and no reasoning-text stream. The worker derives each decision afresh from completed history, using the precomputed public table. Its uniform hypothesis assumption covers all 296 public candidates, even though the game controller chooses actual targets from a smaller collection that is not sent to the worker.

## What the opponent can and cannot access

| Allowed worker input | Excluded from worker messages |
|---|---|
| All public reference words and vectors; vocabulary version | Restricted 20-secret collection |
| Mode | Which public word was actually chosen as the secret |
| Completed human/AI words with ranges or exact ranks, according to mode | Scorer's actual selected-target table or a distinguished target vector |
| Friendly opening chosen independently of the target | Human draft, current hidden locks, evaluator callbacks, private scoring functions |

**Important nuance:** the real secret and its vector are present among the full public pool. The boundary is that the worker is not told *which* candidate is real. It may infer that identity from legitimate feedback; that is the point of the search. It does not privately ask the actual scorer to evaluate extra guesses.

The controller supplies a copy of completed rows, and the runtime explicitly serializes the allowed fields. A worker does not have the page DOM. The actual official scoring closure remains outside the worker. Prediction of hypothetical feedback is distinct from an oracle query against the real secret.

These are application information-flow boundaries, not an anti-cheat security guarantee. The page must own the answer for scoring; a person who opens developer tools can inspect the source and client state. Browser extensions or modified code are outside the casual event game's threat model.

## Turns, failures, and reset

`match.js` manages choosing → both locked → scoring → paired result. It scores exactly the locked human and AI words, checks exact identity, publishes the pair, then resolves human win, AI win, draw, or the ten-round limit. A round-10 win takes priority over the limit.

Neither hidden guess appears as completed history early. Histories reject repeats independently, so both players can choose the same word. The vocabulary panel uses public words, search text, human completed words, and selection availability; it receives no AI choice or rank data.

The search adapter validates returned vocabulary membership and own-history uniqueness. It is not the retired Llama adapter's three-attempt generation loop. A worker error or inconsistent hypothesis set pauses play for explicit recovery; it never substitutes a scripted or random guess. A 15-second worker watchdog terminates stalled work. Reloading/retrying preserves a locked human guess, and match epochs discard late responses after reset or reveal. Recovery attempts do not consume rounds.

Play again/restart recreates the worker and clears the match; MiniLM resources can stay loaded. Refresh discards the match and automatically loads a fresh Friendly game. Old single-player session-storage entries are ignored/removed; no current secret or unfinished guess is restored.

## Caching and cost

- The model runtime uses browser caching for downloaded resources.
- Reference vectors use Cache Storage under `1337-word-vectors-v1`, keyed by vocabulary version and checked against a fingerprint containing all reference words plus the model/library/embedding configuration.
- Each vector must have 384 finite values. Missing, mismatched, or unreadable cached vectors are recomputed; storage write failure is recorded in diagnostics.
- Extra human words can be embedded and retained in the scorer's in-memory map for the current page. They are not exported to the opponent.
- Browser storage can be cleared or evicted. A cache key/fingerprint is not protection against deliberate cache tampering.

No inference API is billed and no server GPU is required. Downloads, browser CPU/memory, and event-network capacity are real resource costs. Cached-worker timings do not imply identical performance after navigation or on another device. No current cold-download or physical-mobile performance guarantee is made.

## Why Llama is not the current opponent

Earlier experiments used **WebLLM 0.2.80**, WebGPU, and the quantized instruct models `Llama-3.2-1B-Instruct-q4f32_1-MLC` and `Llama-3.2-3B-Instruct-q4f32_1-MLC`. They were prompted with game rules, completed public ranks, prior guesses, and rejection reasons. Neither received the answer or private scorer access.

Both could run on the tested Apple Metal adapter. In the bounded comparison, 1B exhausted its retry budget on all five targets; 3B completed four of five ten-guess trials but found no exact answer. Repetition remained frequent. Bigger weights improved formatting/completion in that experiment, not reliable solving. The current search agent was chosen after separate measurement, not silently substituted while retaining an LLM label.

The retired sources remain in `dist/ai-policy.js` and `dist/ai-runtime.js` because tests and historical harnesses reference them. **`dist/index.html` does not load either file or WebLLM.** Running the game needs no Llama download, WebGPU adapter, hardware-acceleration change, or cloud LLM account. Running the historical Llama harnesses explicitly does require their resources and a suitable browser/device.

See [VALIDATION.md](VALIDATION.md) for exact measurements and reproduction paths.
