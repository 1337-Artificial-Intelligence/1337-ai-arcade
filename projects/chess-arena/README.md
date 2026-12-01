# Chess Arena

Chess Arena is an interactive chess challenge where participants
compete against a custom chess engine developed from scratch in C++.

The project is integrated into 1337 AI Arcade as part of the
1337 AI Club Fair, allowing participants to challenge the engine
and explore classical artificial intelligence.

## Original Project

This project was originally developed and is independently
maintained by [@khalil-sohail](https://github.com/khalil-sohail).

- **Repository:** [Chess Engine](https://github.com/khalil-sohail/chess-engine)
- **Integration:** Git submodule
- **Integration branch:** `club-fair`
- **Source directory:** [source/](source/)

The original repository remains the primary location for
development, issues, documentation, and contributions.

## How It Works

The chess engine uses classical artificial intelligence techniques
to evaluate board positions and determine the best available moves.

The engine is based on several concepts:

- Bitboard-based board representation.
- Legal move generation.
- Game tree exploration.
- Position evaluation.
- Search algorithms and pruning techniques.
- Move ordering and search optimization.
- Time management.
- Universal Chess Interface (UCI).

The project also provides a web interface through which users
can interact with the engine.

Unlike neural network-based chess engines, this project primarily
demonstrates search, evaluation, and optimization techniques.

## Club Fair Challenge

Participants compete against the chess engine under predefined
game conditions.

The event challenge include Human vs AI Time-limited game competitions.

## Getting Started

From the root of the arcade repository, initialize the submodule:

```bash
git submodule update --init --recursive projects/chess-arena/source
```

Navigate to the original project:

```bash
cd projects/chess-arena/source
```

Refer to the original project's README for dependencies, build
instructions, configuration, and execution commands.

## Updating the Submodule

The arcade repository tracks a specific commit from the original
project's `club-fair` branch.

Maintainers can update the referenced version by running the
following commands from the arcade repository root:

```bash
git submodule update --remote projects/chess-arena/source
git add projects/chess-arena/source
git commit -m "chore: update chess arena submodule"
git push
```

Submit a pull request to `main` following the arcade contribution
workflow.

## Contributions and License

Development of the chess engine takes place in its original
repository.

Club-specific integration, documentation, and launcher
configuration are maintained within the arcade repository.

