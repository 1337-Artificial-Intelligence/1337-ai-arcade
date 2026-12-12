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

## Deploy on Vercel
Push this folder to GitHub, import it in Vercel as a static project (no build command), deploy.

## Tips
Face your palm to the camera, good light, Player 1 on the left of the screen, Player 2 on the right.
