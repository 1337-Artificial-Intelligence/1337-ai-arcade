# Human vs AI local verification — 2026-12-08

No push, commit or deployment was performed. The existing live site is unchanged.

## Actual Chrome results

Chrome 158.0.8127.108, on the user's Mac. `tests/prepare-human-ai-browser.cjs` generated a temporary copy of the actual application. It fixes the target to ocean and replaces only the opponent's load/request transport with clearly labeled simulation. The actual MiniLM scorer, 296-word reference, AI output parser, three-attempt retry loop, controller, and UI are used. This fixture is never included in `dist` and is explicitly labeled **SIMULATED AI (not Llama)**.

The browser displayed **14/14 checks passed**:

1. Old single-player saved state ignored/cleared; no hints remain.
2. Human-first submission locks while AI is pending; neither scored history is revealed early, and current human word is absent from the AI prompt.
3. AI-first choice stays hidden; human duplicate rejected; both independently choosing beach is allowed.
4. Repeated beach and invalid “two words” trigger validation repairs; only the valid lake response enters scored history.
5. Three invalid responses pause without a winner; Retry keeps the human's locked sand guess.
6. Simulated inference error pauses; retry completes without an automatic loss.
7. Padded uppercase human ` OCEAN ` waits for the other guess, then wins with #1.
8. Next player clears both histories, best ranks, feedback and AI prompt context.
9. AI ocean wins only after the human locks a different word.
10. Both exact answers in one round produce a draw.
11. Reveal cancellation resumes play; confirmation ends without a winner or revealing unfinished guesses.
12. An old response delivered after restart is ignored; the new match uses only its own response.
13. A simulated stalled-inference rejection pauses and recovers.
14. Fresh restart has no stale best or history.

A real refresh after the suite returned to the unloaded setup state with disabled guess controls, empty human/AI histories and no best ranks. No hidden match state was restored. A fixture seeded an older single-player session; the application removed it rather than importing its target/win/hints.

Desktop screenshot: panels side by side with separate best ranks and histories; readable magenta/white text on deep purple. Chrome responsive mode at **390 × 844 CSS pixels** showed the Human panel followed by the AI panel, with a full-width word input and Lock button. This is viewport emulation, not a physical mobile-device test. Developer Tools were closed and device emulation turned off afterward.

The actual production source page was opened locally and its real load button tested: it displayed “The local AI couldn’t start. No match has been lost”, the missing-WebGPU error, and Retry model loading. Human/AI histories stayed empty and guess controls stayed disabled. No fallback bot was substituted.

## Automated checks

`node --test round.test.cjs tests/match.test.cjs tests/ai-runtime.test.cjs`: 25 passing tests. These cover state ordering, exact human/AI/draw outcomes, own duplicates versus independent shared guesses, atomic scoring failure, reveal, stale inference and stale scoring, reference insertion ranks, strict AI output validation, bounded retries, worker watchdog/cancellation, missing WebGPU, and prompts stripped of private fields.

The runtime watchdog test uses shortened fake timers, while exercising the production timeout/worker-termination path. The browser stall test injects the same rejection; it does not wait 60 real seconds. The model evaluation driver is separate from these simulations.

## Real-model evaluation blocker

The clean Llama benchmark stopped before model download: `navigator.gpu.requestAdapter()` returned no adapter. `chrome://gpu` reported WebGPU disabled and GPU access disabled in settings. Model load/cached load, latency, actual invalid-output rates, clean multi-target quality, and behavioral response to feedback remain **unmeasured**. The earlier 664 MB / 109 s findings are user-provided exploratory evidence, not new controlled results. See `model-evaluation/observed.json`.

Brave was also tried without changing settings, but its evaluation surface did not produce usable results. No claims are based on that attempt. No browser settings were changed without approval.

Pending release checks: enable WebGPU and run the clean three-target benchmark and inverted-feedback probe; assess an alternative if Llama proves unsuitable; validate actual GPU inference/recovery and real download errors on event devices; test physical mobile WebGPU support. This local candidate is not a benchmark-approved event release.

Final verification reran the 14-check browser suite after worker-reload and immediate-reset cleanup: **14/14 passed** again. A separate Chrome module probe successfully imported pinned WebLLM 0.2.80, found `MLCEngine`, and found the exact Llama candidate record (registry VRAM estimate 1128.82 MB; not a device measurement). No model inference was performed by that probe.

## Real-model follow-up (separate evidence, after user approval)

Chrome acceleration was enabled and the browser relaunched. An Apple Metal WebGPU adapter became available. The real WebLLM worker was then loaded after fixing a file-URL module-worker bootstrap failure by using a standard Blob worker with dynamic imports. Public-only inputs and worker isolation were preserved; no security settings were relaxed.

`model-evaluation/llama-real-qualification.json` is the raw real-model browser export, and `llama-real-summary.json` contains computed statistics. It is **not simulated-opponent evidence**. Initial loading: 170.5135 s; cached new-worker loading: 1.691 s. All three targets (ocean, mountain, coffee) accepted cloud after rejecting a quoted first answer, then stalled at round 2 with three repeated cloud responses each. Across game trials: 15 generations, 3 accepted, 3 format errors and 9 repeated-own-guess rejections; median generation latency 331.3 ms. No wins. Four separate deterministic feedback probes changed consistently from cloud to piano when ranks/best-clue order were swapped.

The model is feedback-sensitive but did not qualify as a usable opponent with this configuration. The earlier 14 simulated Chrome UI checks remain UI/state-machine evidence only. No commit, push or deployment occurred.

## Recovered bounded real Llama comparison

The interrupted browser-control session was recovered with the original benchmark tab intact and without refreshing/restarting. The full real-model results are in `model-evaluation/bounded-llama-comparison.json`, with computed statistics and a passing audit of all 123 exact request payloads in `bounded-llama-summary.json`. Both models used the corrected retry reason messages and guarded single-word quote normalization, with unchanged generation settings, scorer and three-attempt limit. Five targets were tested, up to ten accepted guesses each; bicycle and honey were held out from retry-prompt adjustment.

1B completed 0/5 ten-guess-or-win trials; 3B completed 4/5. Both had zero wins. No load/inference exceptions occurred; noncompletion was bounded duplicate/format validation exhaustion (five 1B matches, one 3B match). The 3B loaded and inferred on the Apple Metal-3 adapter: 351.399 s initial engine load, 9.7719 s new-worker cached load, 1724 MB runtime-reported parameter fetch. Exact wire bytes and peak device memory remain unknown.

Neither configuration qualifies for reliable event play. These results do not turn the earlier 14 simulated UI checks into real Llama game-flow evidence. A full human-versus-real match, physical mobile inference and cached page-navigation load remain unverified. Current automated tests: 27 pass. UI and scoring were preserved, and no commit, push or deployment occurred.

## MiniLM-guided public-search opponent (current local game)

Llama tuning stopped. The separate prototype first passed actual MiniLM/worker evaluation: search 30/30 wins in 2–3 guesses across ten targets and three opening conditions, versus random 12/600 wins within the same ten-guess budget. All 296 public candidate words also won in free-opening coverage trials within three guesses. Neither search nor random produced duplicates, invalid guesses or technical failures. Search multi-start decision latency: median 0.2 ms, maximum 4.5 ms (worker messaging included, scoring excluded); coverage median 0.1 ms, maximum 13.5 ms. Warm scorer setup 222.6 ms, search initialization 203.6 ms. Sub-millisecond numbers are limited by browser timer resolution. No cold download measurement was made.

`tests/search-prototype/search-evaluation.json` preserves all trial turns and unsuccessful random best ranks. `summary.json` and `summarize.cjs` reproduce metrics and audit 749 decision payloads plus the public initialization: exact 296-word public pool, 384-dimensional public vectors, completed whitelisted word/rank history only. No actual secret, restricted target list, distinguished target vector, actual secret table or scoring capability was passed. The algorithm derives rank predictions for all public hypothetical worlds without querying the actual scorer. Same completed word sea #2 versus sea #201 changed boat versus coffee. Random seeded streams are reused across targets, so the 2% win rate is descriptive rather than an independent-sample statistical result.

After this screen passed, the current game switched locally to the accurately labeled search agent. The layout, colors, state machine, exact rules and MiniLM scoring remain intact. A prominent human-accessible link exposes the same candidate vocabulary. WebGPU and large Llama downloads are unnecessary for this opponent. Historical Llama files/results remain intact and are not merged into search results.

Final Chrome temporary test copy displayed **19/19 real-agent checks passed**, saved in `tests/search-prototype/search-game-checks-final.json`. Controlled targets and human inputs are test-only; AI guesses came from the real isolated search worker. Tests delayed delivery to check simultaneous human locking; they did not replace AI choices. Full observed matches included human exact win, agent win, draw and another coffee match. Agent-win ocean match: human keyboard #181 / agent window #188, then human train #206 / agent ocean #1. Draw: same first round, then both ocean #1. Restart/next player cleared histories, bests and win state. Both injected inference failure and actual worker termination paused without loss; Retry preserved the human lock, reloaded a terminated worker, and completed the round with real search. Reveal confirmation ended without winner.

Automated tests: **33 passed**, including unchanged match/scoring behavior, all-hypothesis rank parity, feedback sensitivity, duplicate exclusion, inconsistent-feedback failure, runtime private-field stripping and public vector export whitelisting. Browser checks used temporary test copies; no test target/hooks ship in `dist`. Physical mobile inference, new visual regression testing, cold downloads and other browsers/devices remain unverified. No commit, push or deployment occurred.

## Friendly range-only default and preserved Challenge mode

Current Friendly mode publishes `{word, range}` histories to both players and the agent. Best guesses tie within a range, keeping the first, with no hidden exact-rank ordering. Worker guesses receive only chronological completed ranges and a secret-independent opener. Challenge retains exact ranks and the original information-seeking opening. Tests perturb hidden ranks inside the same bands and confirm identical public histories/best selections; strict Friendly input rejects exact-rank fields.

Actual Chrome evaluation: all 20 event targets, 20 identical independently seeded opening conditions per target for Friendly, solo and with completed random-human clues (800 Friendly trials). Ten-round budget. All won without duplicate/invalid/technical failure. Median lengths were 5 solo and 4 with human clues; maxima 7 and 6. Wins by round 2: 6/400 (1.5%) solo, 34/400 (8.5%) paired, including three opening exact wins in each condition. Challenge matched the prior short behavior: median two rounds, 14/20 solo and 20/20 paired solved by round two. The same seeded human stream was reused, so results are controlled and do not establish visitor experience or human win rates.

`tests/friendly/friendly-evaluation.json` contains private evaluator analysis and projected worker requests. `summarize.cjs` audits 3661 requests: Friendly histories contain ranges only; no exact-rank or sorted best-clue information is sent; opening schedules match across targets. Summary: `tests/friendly/summary.json`.

Chrome passed **21 Friendly checks** and **19 Challenge regression checks** with real search and actual scoring, saved in `tests/friendly/*game-checks.json`. These retain locking, complete human/agent matches, draws, reset/restart, reveal, inference error recovery and real worker termination/reload. Friendly test copies use a controlled window opener independent of the test secret to arrange reproducible flow checks; evaluation uses twenty separate openers, and production uses crypto randomness. No artificial opponent answers or winning sequence is substituted. Current automated tests: 38 pass. CSS changes only style the mode selector; mobile/visual regression testing was not repeated. No commit, push or deployment occurred.

## Ten-round cap in both modes

The shared controller now ends after ten completed pairs, with exact win/draw resolution taking precedence on round ten. No-winner result is `limit`, displayed as “Round limit reached — no winner” with the secret and final pair/histories retained. Invalid/duplicate human input and AI/scoring recovery do not create completed pairs or consume rounds. New match chooses another secret and clears match state. Display: “Round X of 10”.

47 automated tests passed, including eight full-match final-round outcomes and recovery/score retry boundaries. Chrome displayed 352/352 controlled boundary checks passed, covering Friendly and Challenge human/AI wins, draws and no-winner cap outcomes on round ten, unchanged secret throughout, paired completion counts, persistent finish/results, no round eleven and fresh-secret reset. Browser evidence: `tests/round-limit/browser-results.json`. Tests use actual MiniLM scoring/controller with labeled controlled AI sequences; these are not real-search quality results. Test hooks remain outside `dist`. Mobile visual testing was not rerun. No commit, push or deployment occurred.

## Public vocabulary panel

The main screen exposes all **296 public reference words**, alphabetically, before and during matches. Search uses case-insensitive substring matching and shows total/matching counts. Choosing a button fills the human input without submitting; direct typing and **Lock guess** remain available. A pre-load choice survives the first model load. Human submitted words are marked “used” and disabled; the current hidden AI choice never affects highlighting. Selection is disabled during loading, human lock, between rounds and after the match; search remains usable. Restart clears human used markers and the draft.

The word list scrolls independently (224px desktop, 196px mobile), with native keyboard buttons and visible focus styles. Its only inputs are public vocabulary, search text, human completed words and selection availability—no secret, rank or AI selection. Existing match/scoring rules are unchanged.

Verification: **50 automated tests passed**. Chrome ran **26 passing interaction/layout assertions**, using actual MiniLM and the real search agent in a temporary test copy; results are in `tests/vocabulary/browser-results.json`. These cover selection without submission, pre-load draft retention, manual submission, duplicates, human lock, AI highlighting isolation and restart. Native keyboard testing also confirmed search → Tab to word → Enter fills without submitting, then a separate Enter in the guess input submits. Layout checks passed at 1579 × 959 and emulated 390 × 844: no horizontal overflow, bounded scroll area, 44/46px buttons and mobile stacked panels. The mobile panel was visually inspected and search remained keyboard usable. Physical mobile devices, screen readers and other browsers were not tested.

Reproduce the isolated browser copy with `node tests/vocabulary/prepare.cjs`, then open its printed file URL in Chrome and run its checks. Test-only hooks/controlled targets are absent from `dist`.


## Compact automatic visitor flow

### Visitor-flow verification

**55 automated tests pass**, including the new advancement scheduler tests: one timer per completed pair, already-queued stale callback rejection, confirmation pause/resume, errors/recovery, and all four round-ten outcomes. Existing scoring, Friendly privacy, duplicate, recovery and match tests remain passing.

Chrome's final temporary test copy reported **62 passing assertions / 0 failures** (including repeated layout assertions). Automatic load failure was injected once; its error and Retry appeared, then Retry loaded actual MiniLM and the real search worker. The initial normal paired turn used real inference with delayed delivery to verify human locking and simultaneous publication. Measured advance delay in the first saved run was **2023.9 ms**, with a configured 2000 ms timer. Input cleared/focused and only one next round appeared. Restart/confirmation, reveal, AI failure/recovery and persistent human-win/AI-win/draw/limit outcomes on round ten passed. Boundary cases used labeled controlled opponent words and nine seeded prior rows to reach round ten; these are lifecycle checks, not search-quality results. No test controls or targets ship in `dist`.

The desktop layout passed without page scrolling at **1366 × 768** and **1366 × 625**, including final outcomes with both histories visible and internally scrollable. This check found and fixed crowding from the AI hidden-guess placeholder: it disappears after reveal, and final messages no longer consume history space. The earlier saved run passed at emulated **390 × 844**; final responsive checks passed in a reported **697 × 319** document viewport, despite the device toolbar being set to 390 × 844. Physical phones and the final exact 390 × 844 viewport were not independently reverified after the history-space fix. No text scaling or content clipping is used to force the desktop fit. Native keyboard submission and automatic clearing/focus were observed. Finally, the unmodified `dist/index.html` automatically showed progress, reached Ready, enabled/focused the input and locked the real AI guess without a start click.

Evidence: `tests/visitor/browser-results.json` preserves the first 36-assertion run; `final-observations.json` records the final native Chrome observations. The final raw download could not be saved because Chrome's native Save button remained disabled. This does not replace the saved initial raw results. Physical mobile performance, fresh downloads, other browsers and screen readers remain unverified. Nothing was committed, pushed or deployed.

Run automated checks:

```sh
node --test round.test.cjs tests/*.test.cjs tests/search-prototype/search.test.cjs tests/friendly/friendly.test.cjs
```

Run the isolated browser checks with `node tests/visitor/prepare.cjs`, open its printed file URL in Chrome, and click **Run checks**. Test-only controls intentionally differ from the clean visitor page.

