# NEON CLASH — Official Club Edition

Two-player AI Rock Paper Scissors. One computer, one webcam. Everything runs in the browser.

## Run it (Windows, Mac, Linux)

The camera only works from `localhost` or HTTPS, so do NOT double-click `index.html`.
Extract the ZIP, open a terminal inside the folder, then run ONE of these:

    python3 -m http.server 8000      (Windows: python -m http.server 8000)
    npx serve .                      (if you have Node.js)

Open http://localhost:8000 in Chrome or Edge and click "Enable camera".

Keep the folders `mediapipe/` and `assets/` next to `index.html`.
No internet is needed for the AI. Fonts (Orbitron, Inter) load from Google when online;
offline, the game falls back to system fonts.

### or simply
you can use official web site [from the link bellew](https://7ajarawara9ami9as.vercel.app/) 

## Tips
Face your palm to the camera, good light, Player 1 on the left of the screen, Player 2 on the right.

## How the AI works
1. MediaPipe Hands (a neural network, running locally) finds 21 points on each hand.
2. A soft-scoring classifier rates how extended each finger is and picks Rock, Paper or Scissors only when one clearly beats the others. The thumb is ignored.
3. Each player's last clear gesture is remembered; if a move is unclear at the end of the capture window, that last clear move is used ("Last clear move used").


## Auto-Start (continuous play)
With "Auto-Start when Both Ready" on, rounds repeat by themselves: result, 3 s pause (6 s after a match ends), then the next round starts once both players hold a hand in view. Turn the option off to stop.

## Guide on entry
The how-to-play guide opens every time the game is opened. "Skip" closes it. Tick "Don't show this again" to hide it on later visits. The "? How to play" buttons (welcome screen and header) open it again.
