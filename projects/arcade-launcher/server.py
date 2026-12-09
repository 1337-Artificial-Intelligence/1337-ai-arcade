#!/usr/bin/env python3
"""Local stand server for the 1337AI Arcade Showcase.

Serves static files and auto-discovers developer JSON files in ./games/
via GET /api/games (ignoring files starting with '_' and 'index.json').
"""

import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
GAMES_DIR = ROOT_DIR / "games"
PORT = int(os.environ.get("PORT", "8000"))


def read_all_games() -> list[dict]:
    if not GAMES_DIR.exists():
        return []

    games = []
    for path in sorted(GAMES_DIR.glob("*.json")):
        if path.name.startswith("_") or path.name == "index.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                games.append(data)
        except Exception as exc:
            print(f"[WARN] Skipping invalid JSON {path.name}: {exc}")
    return games


class ArcadeHandler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/games":
            payload = json.dumps({"games": read_all_games()}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()


def main() -> None:
    handler = partial(ArcadeHandler, directory=str(ROOT_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    print(f"1337AI Arcade Stand running at http://localhost:{PORT}")
    print(f"Reading game JSON files from: {GAMES_DIR}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down 1337AI Arcade Stand.")
        server.server_close()


if __name__ == "__main__":
    main()
