# 1337AI Club Stand — Human vs Machine Arcade

A no-scroll, single-screen modern arcade landing page for the **1337AI** club showcase at 1337 School.

## Quick Start (Laptop Stand Mode)

Double-click **`start.bat`** or run:

```bash
python server.py
```

Then open `http://localhost:8000` in your browser (press `F11` for fullscreen kiosk mode on the stand laptop).

> **Adding Developer Games:**
> Drop each developer's `.json` file into the `games/` folder and any optional local cover image into `assets/games/`.
> `server.py` automatically discovers every `.json` file in `games/` (ignoring `_template.json` and `index.json`), up to **6 games max**.

---

## JSON Schema for Game Developers

Share `games/_template.json` or the specification below with every 1337AI developer. Each developer submits **one `.json` file** (e.g., `my-game.json`) and optionally an image file.

```json
{
  "title": "Neon Pong RL",
  "shortDescription": "1-2 short sentences shown on the back of the card when hovering.",
  "detailedDescription": "Full explanation shown in the popup overlay when the card is clicked.",
  "howToPlay": [
    "Step 1: Controls (e.g., W/S or Arrow keys to move).",
    "Step 2: Core objective.",
    "Step 3: Win condition against the AI."
  ],
  "gameUrl": "http://localhost:3001",
  "image": "assets/games/neon-pong.png",
  "author": "Member Name / 1337 Login",
  "aiType": "Deep Q-Network",
  "genre": "Reflex Arcade",
  "order": 1
}
```

### Field Reference

| Field | Required | Type | Description |
| :--- | :--- | :--- | :--- |
| `title` | **Yes** | `string` | Game title shown on the card front, back, and detail modal. |
| `shortDescription` | **Yes** | `string` | Concise summary shown when hovering over the card (recommended: 80–150 characters). |
| `detailedDescription` | **Yes** | `string` | Full description shown in the modal when the card is clicked. |
| `howToPlay` | **Yes** | `string[]` or `string` | Array of step-by-step instructions (rendered as numbered arcade steps) or a newline-separated string. |
| `gameUrl` | **Yes** | `string` | Local or remote URL opened in a new tab when clicking **INSERT COIN & PLAY**. |
| `image` | Optional | `string` | Relative path to a local image (e.g. `assets/games/my-game.png` or `.jpg`/`.webp`/`.svg`). Leave `""` or omit to use automatic neon arcade artwork. |
| `author` | Optional | `string` | Developer name or 1337 login (defaults to `"1337AI Member"`). |
| `aiType` | Optional | `string` | AI technique badge, e.g. `"RL"`, `"Minimax"`, `"LLM"`, `"CNN"`. |
| `genre` | Optional | `string` | Arcade category badge shown on the card front. |
| `order` | Optional | `number` | Display order (`1`–`6`). |
