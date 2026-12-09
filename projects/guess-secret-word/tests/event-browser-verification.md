# Event update — observed Chrome verification, 2026-12-05

Used an isolated copy of `dist`, with controlled first target ocean, second target forest, and a separate sessionStorage key. Normal model loading, actual individual-word local inference, the production reference-vector cache and production rank calculation were used. No mock embeddings or rank values were supplied. Controlled target logic remains outside `dist`.

| Check | Chrome observation |
| --- | --- |
| Loading gate | Input, submit, hints and reveal disabled while preparing; Ready enabled them. |
| Reference word rank | Against ocean, sea gave #2 “Very close” without winning. |
| Persistent best | Keyboard gave #181 “Keep exploring”; best remained sea #2. Feedback explicitly said best stayed sea. |
| Outside vocabulary | Seaside gave #8; seashore gave #4. Neither word exists in the 296-word reference set. |
| Progressive hints | Three clicks showed the three ocean hints in order; all previous hints stayed visible. Button became disabled “All 3 hints shown”. Guess count stayed at 3 during hint use. |
| Reveal cancel | Confirmation explained the round would end without a win. “Keep exploring” dismissed it and left input active. |
| Refresh | Best sea #2, three guesses and three revealed hints survived refresh; reference-vector cache hit was true. |
| Reveal confirm | Revealed ocean with “A word worth discovering” and explicitly “without a win”. Best remained sea #2, never #1. Guess form and hint/reveal controls disappeared. |
| Next player after reveal | Finish vanished; history 0, best empty, input blank and enabled, hint button reset to 1 of 3, hints empty, feedback and confirmation gone. New controlled target forest's first hint was “Think about a natural place.” |
| Exact win | Visibly entered ` FOREST `, then submitted. Showed “You found it!”, forest #1 “Exact match”, 1 guess and 1 hint in the finish summary. Guess form disappeared. |
| Next player after win | Reset the same state again; a fresh sea guess was accepted as guess 1 with #22 “Close” for the next random target. |
| Visitor layout | Screenshot showed text rank labels and a persistent best card; raw decimals and technical configuration remained behind the closed footer. |

First-build and cached-reference costs were read from actual device diagnostics; see `event-performance.json`. Rank scan/cosine samples were 0.1 ms; outside-vocabulary seashore inference 5.6 ms, total submission handler 5.9 ms. These are samples on this Mac, not worst-case estimates.

After this test pass, per-round diagnostics were also cleared when starting another round so previous-player measurement words do not linger in the footer. This small cleanup was checked separately in the production page.

Not verified: real network/download/storage failures, mobile layout, other browsers, hosted deployment, and visitor comprehension in a live event. The publication source host could not resolve from the command environment. Existing historical browser verification remains in `browser-verification.md`.
