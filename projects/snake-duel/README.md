# Snake Duel

Snake Duel is the human-versus-AI Snake challenge of the **1337 AI Arcade**, powered by [Learn2Slither](https://github.com/khalil-sohail/Learn2Slither), a deep reinforcement learning project developed by [Khalil Sohail](https://github.com/khalil-sohail).

Challenge a trained Snake agent, play manually, or watch the AI navigate the board. Unlike a scripted bot, the agent learns its movement decisions through experience using a Deep Q-Network (DQN).

## Game Modes

| Mode | Description |
| --- | --- |
| **Human vs AI** | The arcade challenge: compete against the trained agent for the higher score in the dedicated arcade mode, where available. |
| **Human Playing** | Play Snake manually using the keyboard. |
| **Agent Playing** | Watch the trained agent play with greedy or exploratory action selection. |
| **Watch Training** | Observe the agent learning interactively. |

## Game Rules

- Green apples increase snake length and score by one.
- Red apples decrease snake length and reduce the score by one, with a minimum score of zero.
- Colliding with a wall or body, or shrinking until the snake is empty, ends the run.
- Use the arrow keys or WASD to control the snake.

## Technology Stack

| Component | Technology |
| --- | --- |
| Programming language | Python |
| Reinforcement learning | PyTorch, Deep Q-Network (DQN) |
| Environment | Custom Snake simulation, NumPy, Gymnasium spaces |
| Graphics | Pygame |
| Training | Multi-board curriculum, bucket-specific experience replay |

The agent uses a fixed 33-feature observation and a `33 → 256 → 256 → 4` neural network to select one of four movement directions. A single policy can run on any supported square board size from 5×5 to 500×500 without changing the network architecture or retraining for each size.

The reported training curriculum covers 20 board sizes from 5×5 to 100×100. Strong performance on other board sizes is not guaranteed.

## Requirements

- Python 3.10 or later, subject to the pinned dependency versions
- pip and venv
- A graphical desktop environment for interactive play
- PyTorch-compatible CPU or NVIDIA GPU with CUDA support

The application can use CPU when CUDA is unavailable. The upstream dependency file includes platform-specific NVIDIA/CUDA packages, so installation may require a compatible Python and platform combination.

## Run Locally

From the root of `1337-ai-arcade`, initialize the Snake Duel submodule if needed:

```bash
git submodule update --init --recursive -- projects/snake-duel/source
```

Enter the source directory and create a virtual environment:

```bash
cd projects/snake-duel/source
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Fish shell, activate with `source .venv/bin/activate.fish` instead. On Windows, use the activation script under `.venv\Scripts\` appropriate to your shell.

Use the root `requirements.txt` inside `source/`, not the alternate dependency snapshot under `src/`.

### Launch the Game

```bash
python src/main.py
```

### Challenge Mode

```bash
python src/main.py --weights models/snake_sessions_10x10_BEST.pth -b 22 -f 10
```

This opens the graphical lobby. Select the desired game mode. Use the Human vs AI mode for the arcade challenge if it is available in the pinned `club-fair` revision.

### Watch the Trained Agent

```bash
python src/main.py -m AGENT_PLAYING_EI \
    --weights models/snake_curriculum_multiboard_BEST.pth \
    --board 10 --fps 15
```

The bundled curriculum checkpoint allows you to run the trained agent without training a new model.

### Play Manually

```bash
python src/main.py -m HUMAN_PLAYING --board 10
```

### Controls

| Control | Action |
| --- | --- |
| Arrow keys / WASD | Move the snake. |
| `+` / `P` | Increase FPS by 5. |
| `-` / `M` | Decrease FPS by 5. |
| Space with `--fps 0` | Advance one move at a time. |

## Pretrained Models

| Checkpoint | Description |
| --- | --- |
| `models/snake_sessions_10x10_BEST.pth` | Specialized model trained on a 10×10 board. |
| `models/snake_curriculum_multiboard_BEST.pth` | Shared policy trained across 20 board sizes. |

The curriculum checkpoint is intended for demonstrations across different board sizes. Both checkpoints can be loaded without running the training pipeline.

## Performance

The original Learn2Slither project reports the following greedy-policy evaluation results:

| Model | Evaluation scope | Games | Mean score | Best score |
| --- | --- | ---: | ---: | ---: |
| Specialized | 10×10 | 250 | 19.39 | 39 |
| Curriculum | 5×5–100×100 | 2,000 | 32.31 | 79 |

These are separate experiments, not directly comparable measures of performance. The curriculum mean combines different board sizes, and neither result guarantees future scores or competitive wins. No held-out board-size benchmark is reported.

## Evaluation and Development

Run these commands from `projects/snake-duel/source/` with the virtual environment activated.

Evaluate the supplied curriculum model:

```bash
python src/main.py -m EVALUATE \
    --weights models/snake_curriculum_multiboard_BEST.pth \
    -eval 100
```

With the supplied checkpoint and default curriculum budget, this evaluates 100 games on each of the 20 curriculum boards. Evaluation runs without opening a graphical window.

For training, checkpoint restoration, reward settings, architecture details, and full evaluation results, refer to the [original Learn2Slither documentation](https://github.com/khalil-sohail/Learn2Slither) or the [README in the pinned source](./source/README.md).

## Source Repository

Snake Duel integrates Learn2Slither as a Git submodule rather than duplicating its source code.

- **Repository:** [khalil-sohail/Learn2Slither](https://github.com/khalil-sohail/Learn2Slither)
- **Integration branch:** [`club-fair`](https://github.com/khalil-sohail/Learn2Slither/tree/club-fair)
- **Submodule:** `projects/snake-duel/source/`

The arcade repository pins a specific commit so that club members use the same version. After pulling arcade updates, synchronize the submodule from the arcade root:

```bash
git submodule update --init --recursive -- projects/snake-duel/source
```

Changes to the Snake environment, agent, and training pipeline belong in the original repository. Arcade-specific integration and documentation changes belong here.

## Credits

- **Original project:** Learn2Slither
- **Developer:** [Khalil Sohail](https://github.com/khalil-sohail)
- **Arcade:** [1337 Artificial Intelligence Club](https://github.com/1337-Artificial-Intelligence)

Part of the [1337 AI Arcade](../../README.md).
