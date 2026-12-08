# Chess Arena

Chess Arena is the human-versus-AI chess challenge of the **1337 AI Arcade**, powered by [Bitboard](https://github.com/khalil-sohail/chess-engine), a native chess engine and web-based analysis platform developed by [Khalil Sohail](https://github.com/khalil-sohail).

Challenge the engine in a timed game, practice with engine-assisted feedback, or analyze chess positions in an interactive browser interface.

## Game Modes

| Mode | Description |
| --- | --- |
| **Fair Play** | Play a timed game against the engine without hints, evaluation feedback, or takebacks. This is the mode intended for the arcade challenge. |
| **Training** | Improve your play with move reviews, progressive hints, position evaluations, and takebacks. |
| **Analysis** | Explore positions, import FEN or PGN, and inspect engine evaluations and principal variations. |

## Technology Stack

| Component | Technology |
| --- | --- |
| Chess engine | C++23, bitboards, UCI |
| Frontend | Next.js, React, TypeScript |
| Backend | Node.js, TypeScript, WebSocket |
| Build and tooling | GNU Make, npm, Python 3 |

The engine uses legal move generation, tapered evaluation, alpha-beta search, iterative deepening, transposition tables, Polyglot opening books, and time management.

The web application communicates with the native engine through a Node.js WebSocket session manager. The application and engine endpoint are served from the same port.

## Requirements

- Linux or a compatible POSIX environment
- GNU Make
- A GCC-compatible C++23 compiler (`g++`) with pthread support
- Python 3
- Node.js (20.19+ on 20.x, 22.13+ on 22.x, or 24+)
- npm

## Run Locally

From the root of `1337-ai-arcade`, initialize the Chess Arena submodule if needed:

```bash
git submodule update --init --recursive -- projects/chess-arena/source
```

Enter the source directory and install the dependencies:

```bash
cd projects/chess-arena/source
make setup
```

Start the optimized application for the arcade demonstration:

```bash
make prod
```

Open **[http://127.0.0.1:3000](http://127.0.0.1:3000)** and select **Fair Play** to challenge the engine.

Press `Ctrl+C` in the terminal to stop the application.

### Development Mode

```bash
make dev
```

Development mode supports incremental engine builds and frontend hot reload. Run development and production modes separately in the same checkout.

### Optional Configuration

If port `3000` is already in use, start the application on another port:

```bash
PORT=3100 make prod
```

Open [http://127.0.0.1:3100](http://127.0.0.1:3100) instead.

For persistent configuration, use the `.env` file in `projects/chess-arena/source/`. See the upstream documentation for engine pool settings and other options.

The default configuration supports two concurrent engine sessions, with additional clients waiting in a queue. The application is intended for trusted local clients, not unrestricted public access.

## Development Commands

Run these commands from `projects/chess-arena/source/`.

| Command | Description |
| --- | --- |
| `make help` | List available commands. |
| `make setup` | Install locked npm dependencies. |
| `make dev` | Start the development application. |
| `make build` | Build optimized production artifacts. |
| `make prod` | Start the production application. |
| `make test` | Run engine and web tests. |
| `make verify` | Run comprehensive verification, including browser regression tests. |
| `make clean` | Remove generated application builds. |

The browser regression tests require Google Chrome or Chromium. Stop running servers before cleaning or rebuilding their output.

## Source Repository

Chess Arena integrates Bitboard as a Git submodule rather than duplicating its source code.

- **Repository:** [khalil-sohail/chess-engine](https://github.com/khalil-sohail/chess-engine)
- **Integration branch:** [`club-fair`](https://github.com/khalil-sohail/chess-engine/tree/club-fair)
- **Submodule:** `projects/chess-arena/source/`

The arcade repository pins a specific commit of Bitboard so that club members use the same version. After pulling arcade updates, synchronize the submodule from the arcade root:

```bash
git submodule update --init --recursive -- projects/chess-arena/source
```

Engine and web application changes belong in the original repository. Arcade-specific integration and documentation changes belong here.

For detailed engine documentation, configuration, screenshots, and offline tuning instructions, refer to the [Bitboard project](https://github.com/khalil-sohail/chess-engine) and the README inside `source/`.

## Credits

- **Original project:** Bitboard Chess Engine and Analysis Platform
- **Developer:** [Khalil Sohail](https://github.com/khalil-sohail)
- **Arcade:** [1337 Artificial Intelligence Club](https://github.com/1337-Artificial-Intelligence)

Part of the [1337 AI Arcade](../../README.md).
