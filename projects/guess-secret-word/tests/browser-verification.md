# Chrome controlled verification — 2026-12-03

Used `node tests/prepare-browser-check.cjs` to generate a disposable copy of the current production page and round script in the system temporary directory. Only the generated copy had a fixed first target (`ocean`) and a checkbox that threw a simulated loading error inside the existing loading try/catch. The checkbox did not replace the model or its inference. Later rounds used the original random selection excluding the previous target. No production files were changed.

Observed through Chrome's accessibility state after actual UI interactions:

| Check | Observed result |
| --- | --- |
| Initial simulated loading failure | Visible “Could not load the model” error with “Simulated model-loading failure (test only)” details and Retry loading button. Guess input and button disabled; history count 0. |
| Remove failure and retry | Unchecked simulation, clicked Retry loading. Saw “Preparing the model…” and progress 100 with input disabled, then “Ready · Model loaded in 0.22 s · Local inference,” input/button enabled. |
| Submit `sea` against controlled `ocean` | History count 1, `sea 0.8589 similarity`, “Guess added. Follow the clues.” No win screen; input/button remained enabled. Actual individual-word local MiniLM inference, not a mocked score. |
| Submit ` OCEAN ` | Confirmed the field visibly contained both surrounding spaces and uppercase before submitting. Then saw “You found it!”, “The word was ‘ocean’. You found it in 2 guesses.” History included `ocean Exact match` and the prior sea guess. Input and Guess button disabled. |
| Start another round | Win heading/text/button disappeared; history count 0; empty-history prompt restored; previous feedback and guesses absent; input blank and enabled; Guess enabled. |
| Guess again after reset | `sea` was accepted despite having been guessed in the previous round. Count became 1, feedback reappeared, and `sea 0.3233 similarity` was displayed. No win screen. |

All requested checks passed. No game fixes were needed. This verification used local file loading in Chrome and the browser-cached quantized WASM model. It did not exercise a real network/model download failure, uncached download progress, other browsers, or hosted deployment. The injected failure verifies the existing error/retry path rather than every possible backend failure mode.

The individual-word `sea` score differs from the earlier batched experiment's 0.874145. This report records the actual game score. The cause of that numerical difference was not investigated in these flow checks.
