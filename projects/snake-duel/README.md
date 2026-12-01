# Snake Duel

Snake Duel is an interactive deep reinforcement learning challenge
where human participants compete against an AI agent trained
to play the classic Snake game.

The project is integrated into 1337 AI Arcade as part of the
1337 AI Club Fair event, demonstrating how an artificial intelligence
agent can learn through interaction with its environment.

## Original Project

This project was originally developed and is independently
maintained by [@khalil-sohail](https://github.com/khalil-sohail).

- **Repository:** [Learn2Slither](https://github.com/khalil-sohail/Learn2Slither)
- **Integration:** Git submodule
- **Integration branch:** `club-fair`
- **Source directory:** [source/](source/)

The original repository remains the primary location for
development, issues, documentation, model training, and
contributions.

## How It Works

The AI agent learns to play Snake using reinforcement learning,
specifically a Deep Q-Network (DQN).

Instead of relying on manually programmed gameplay strategies,
the agent learns by interacting with its environment and
receiving rewards or penalties based on its actions.

The learning process involves:

- Environment state representation.
- Neural network-based action evaluation.
- Reward and penalty mechanisms.
- Exploration and exploitation.
- Experience replay.
- Deep Q-Learning.
- Progressive improvement through repeated training episodes.

The agent learns to collect beneficial apples, avoid harmful
apples, navigate the environment, and survive for as long
as possible.

## Technology

- Python
- PyTorch
- NumPy
- Pygame
- Gymnasium-compatible environment
- Reinforcement Learning
- Deep Q-Networks

## Club Fair Challenge

Participants compete directly against a trained AI agent
in a dedicated Human vs AI game mode.

Both the human player and the AI have their own game
environments and compete under comparable conditions.

The objective is to outperform the trained agent based
on the challenge's configured scoring rules.

Participants who defeat the AI may receive rewards and
earn points on the arcade leaderboard.

## Getting Started

From the root of the arcade repository, initialize the submodule:

```bash
git submodule update --init --recursive projects/snake-duel/source
```

Navigate to the original project:

```bash
cd projects/snake-duel/source
```

Refer to the original project's README for dependencies,
installation instructions, available game modes, pretrained
models, training commands, and execution instructions.

## Updating the Submodule

The arcade repository tracks a specific commit from the original
project's `club-fair` branch.

Maintainers can update the referenced version by running the
following commands from the arcade repository root:

```bash
git submodule update --remote projects/snake-duel/source
git add projects/snake-duel/source
git commit -m "chore: update snake duel submodule"
git push
```

Submit a pull request to `main` following the arcade contribution
workflow.

## Contributions and License

Development and training of the AI agent take place in the
original repository.

Club-specific integration, documentation, and launcher
configuration may be maintained within the arcade repository.
