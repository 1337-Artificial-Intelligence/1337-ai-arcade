# Guess the Secret Word — Human vs AI

A browser game for the **1337 AI Club**: a visitor and an AI search agent try to discover the same hidden English word. They choose independently, lock one guess each, then reveal their closeness feedback together. A match lasts at most **ten rounds**.

The current opponent is a **MiniLM-guided search algorithm**. MiniLM supplies semantic embeddings; JavaScript search chooses the guesses. **Llama is not loaded by the game.** Earlier Llama experiments and their measured limitations are preserved for reproducibility.

**Contributor:** [Mohamed Aqlil](https://github.com/mohamedaqlil).

## Quick start

From the club repository root:

```sh
cd projects/guess-secret-word
python3 -m http.server 8080 --directory dist --bind 127.0.0.1
```

Open **http://localhost:8080/** in Chrome or Edge. Choose a mode and click **Load local AI & play**. Keep this terminal running; press **Ctrl+C** to stop it. If port 8080 is occupied, use another port and open the matching URL.

There is **no npm install, build step, account, API key, inference server, or paid API**. Python only serves static files; all model inference, official scoring, and opponent decisions happen in the visitor's browser. Another static server can serve `dist/` instead of Python.

### Requirements and first visit

- Python 3 for the example server; no Python packages are required.
- A modern browser with WebAssembly, Web Workers, and sufficient memory/storage for MiniLM and the vocabulary embeddings. Chrome desktop is the verified environment. **WebGPU is not required.**
- Internet on first use to download Transformers.js, its runtime resources, and the model files from the CDN/Hugging Face. No model weights are committed to this repository.
- Browser caches speed up later visits, but can be evicted. The app is **not guaranteed to start offline**: it has no offline app-shell service worker.

Use localhost or HTTPS rather than opening the HTML as a `file://` URL; browser workers and caches behave more reliably on these origins. Each browser tab has its own match. There is no shared-phone session, multiplayer backend, or leaderboard integration.

## How to play

1. Choose **Friendly** (default) or **Challenge**, then load the game. Mode is fixed for the session; refresh to change it.
2. Type one English word, or select one from the **Choose a word** panel. Selecting a word only fills the input.
3. Press **Lock guess**. Your word cannot change for that round. The AI chooses in parallel; its current word stays hidden until both guesses are locked.
4. The game reveals both words and their feedback together. Use both completed histories, then press the next-round button to continue.
5. Find the exact secret before the AI. If both find it in the same round, the match is a draw.

There is no countdown. An exact match on round 10 still wins. If neither player finds the secret after ten completed pairs, the answer is revealed with **“Round limit reached — no winner”**. The result stays visible until a new match starts. Invalid input, duplicates, and recovery attempts consume no extra rounds.

**Reveal** and **Restart** require confirmation. Revealing ends the current match without a winner; restart abandons it and starts fresh. **Next player** clears histories, guesses, best feedback, and errors, then chooses another secret. Refresh starts over at setup; it does not restore unfinished matches. Model caches remain.

### Input and word bank

The panel lists all **296 public reference words**, alphabetically, with substring search and matching counts. It is visible before loading and during play. Human-used words are marked and disabled; selection is disabled after locking and between rounds. AI choices do not affect the word-bank highlighting.

Direct typing is also supported, including guesses outside the reference list. Input is trimmed and lowercased, then must contain **1–48 letters A–Z**. The validator checks this syntax, not membership in an English dictionary. A player cannot repeat their own earlier word; both players may independently choose the same word. Spelling variants, plurals, and synonyms do not count as exact wins.

## Secrets, similarity, and ranks

These are three different things:

| Item | Meaning |
|---|---|
| **20 possible secrets** | The game's target collection in `dist/data.js`. A new match randomly picks one, excluding the previous secret when available. |
| **296 reference words** | A fixed, manually curated public list containing all 20 secrets. It also supplies the search agent's candidate pool. |
| **Closeness rank** | A guess's position relative to those reference words, determined by similarity to the current secret. Lower is closer. |

The reference vocabulary stays the same across matches; its similarity ordering changes with the secret. During one match, the secret and scoring rule stay fixed. A rank is neither a probability nor a position among the submitted guesses.

The exact secret is always **#1**. A synonym can be very close without winning: if the secret is `ocean`, `sea` does not win. A typed word outside the reference vocabulary gets an insertion rank, potentially **#297**.

| Mode | Feedback shown to both players | Opponent opening |
|---|---|---|
| **Friendly** | #1, #2–10, #11–30, #31–80, or #81+ | A fresh random public word, independent of the secret |
| **Challenge** | The exact rank | A deterministic information-seeking word; currently `window` with this model/vocabulary |

Friendly best guesses tie within a range; the earliest is kept. Exact ranks are not sent to the Friendly opponent or used to sort its clues. Challenge is substantially stronger because exact ranks can identify a secret quickly in this small vocabulary.

## The AI in brief

| Component | Used in the current game |
|---|---|
| Pretrained embedding model | [`Xenova/all-MiniLM-L6-v2`](https://huggingface.co/Xenova/all-MiniLM-L6-v2), the ONNX conversion of [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Browser library | `@xenova/transformers@2.17.2`, imported from jsDelivr |
| Inference | Quantized ONNX model, WebAssembly, one thread |
| Embeddings | Mean pooling, normalized 384-dimensional vectors; **one word per inference call** |
| Similarity | Cosine similarity |
| Opponent | A JavaScript hypothesis-filtering and information-seeking search agent in a Web Worker |
| Training for this project | None: pretrained weights are reused; no fine-tuning or reinforcement learning |
| LLM / prompts in normal play | None; Llama/WebLLM exist only in retired experiments |

The scorer privately owns the selected secret. The search worker receives the **entire public vocabulary and its embeddings**, then only **completed** human/AI word-and-feedback pairs. It predicts how feedback would look for hypothetical secrets, eliminates incompatible possibilities, and chooses an unused guess expected to narrow the remaining possibilities.

The actual secret's word and vector necessarily appear somewhere in the public candidate pool; **nothing marks which candidate is the real answer**. The worker does not receive the restricted 20-secret collection, the scorer's selected-target index, the current human draft, or a private scoring callback. Only the two officially locked guesses are scored against the real secret each round.

Read **[AI and scoring details](docs/AI.md)** for the model settings, rank definition, search objective, information boundaries, caching, and Llama comparison. Read **[validation and measured results](docs/VALIDATION.md)** for evidence and limits.

## Source map

The `dist/` directory contains **editable, hand-written source**, despite its name. No generated bundle is needed.

| File | Responsibility |
|---|---|
| `dist/index.html`, `dist/style.css` | Visitor interface, club color direction, responsive layout |
| `dist/app.js` | Loading, DOM updates, mode selection, restart/recovery, and UI wiring |
| `dist/data.js` | 20-secret collection and 296-word reference vocabulary |
| `dist/ranks.js`, `dist/feedback.js` | Cosine/rank rules and Friendly range conversion |
| `dist/scorer.js` | MiniLM inference, embedding caches, and official scoring |
| `dist/match.js` | Simultaneous locks, paired reveal, outcomes, and ten-round limit |
| `dist/search-core.js` | Hypothetical ranks, feedback filtering, and guess selection |
| `dist/search-runtime.js` | Worker creation, explicit public messages, validation, and watchdog |
| `dist/vocabulary.js`, `dist/reference.html` | Searchable word bank and public vocabulary explanation |
| `dist/ai-policy.js`, `dist/ai-runtime.js` | **Retired Llama code**, retained for experiment tests; not loaded by `index.html` |
| `tests/` | Unit tests, isolated evaluation harnesses, and recorded browser evidence |

To change possible answers or the reference vocabulary, edit `data.js`. Keep every secret in the public pool, update `REFERENCE_VERSION` when the vocabulary changes, synchronize the explanatory `reference.html`, and rerun tests/evaluation. Counts, rank bands, and measured performance in the documentation must then be reviewed; the existing results apply to the current 20/296 configuration.

## Run the automated checks

From `projects/guess-secret-word`, with a modern Node.js installation supporting `node:test` and the built-in `fetch`/`Response` globals:

```sh
node --test round.test.cjs tests/match.test.cjs tests/ai-runtime.test.cjs tests/search-prototype/search.test.cjs tests/friendly/friendly.test.cjs tests/round-limit.test.cjs tests/vocabulary.test.cjs
```

No npm dependencies or model downloads are needed for these unit tests. Some explicitly test the retired Llama adapter; passing them does not mean that Llama is the current opponent. Recorded results and instructions for real-model browser checks are in [VALIDATION.md](docs/VALIDATION.md).

## Event use and limitations

Load and try the game on the actual event laptop before visitors arrive. Browser caches are specific to the origin/profile; a warm file-URL test does not establish a warm localhost load. Keep the public word bank available and use Friendly for visitors. Each new player starts a fresh match; their guesses are not uploaded by the application.

The search agent is deliberately adapted to a small, known vocabulary. It can be much stronger than a person; longer Friendly matches do not establish balanced human win rates. MiniLM measures learned associations, not an objective dictionary definition of closeness. Ambiguous words and unfamiliar spellings may produce surprising feedback.

Desktop Chrome and emulated mobile layouts were checked. Physical mobile inference, screen readers, and other browsers were not qualified. Network/cache failures can still occur. Loading and worker failures show recovery controls; they never invent an AI guess or award an automatic loss. This is a casual client-side game: a person using developer tools can inspect the answer, so it is not an anti-cheat tournament system.

The purple, magenta, and white styling follows the club logo's visual direction; the CSS values are **not claimed to be official brand hex codes**.

## licenses
Project code falls under the club repository's [MIT license](../../LICENSE). Third-party model/runtime licenses remain separate. The MiniLM model cards list **Apache-2.0**; see their linked repositories for the applicable terms and attribution. Transformers.js and its runtime dependencies are downloaded from upstream rather than vendored here; see the [Transformers.js project](https://github.com/huggingface/transformers.js). Retained Llama experiment code may download models under their own upstream licenses when explicitly run; it is not needed to play.
