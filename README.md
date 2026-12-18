# 1337 AI Arcade

> Beat the Machine.

**1337 AI Arcade** is a collection of interactive AI-powered games, experiments, and challenges developed by the [1337 AI Club](https://github.com/1337-Artificial-Intelligence).

Originally created for the 1337 Club Fair, the arcade serves as an evolving showcase of the club's projects, creativity, and technical expertise, bringing artificial intelligence beyond theory through interactive, competitive, and educational experiences.

From competing against reinforcement learning agents to challenging chess engines and interacting with computer vision systems, visitors can discover, experiment with, and experience the club's work in a fun and accessible way.

## Projects

| Project | Description | AI Domain | Status | Contributors |
|---|---|---|---|---|
| [Chess Arena](projects/chess-arena) | Challenge a chess engine in a game of strategy and calculation. | Search & Optimization | Playable | [Khalil Sohail](https://github.com/khalil-sohail) |
| [Snake Duel](projects/snake-duel) | Compete against a trained AI agent in the classic Snake game. | Reinforcement Learning | Playable | [Khalil Sohail](https://github.com/khalil-sohail) |
| [Rock Paper Scissors](projects/rock-paper-scissors) | — | — | Playable | [Youssef Ennajar](https://github.com/youssenna) |
| [Ghost Chase](projects/ghost-chase) | Escape an AI-controlled ghost while competing against an autonomous runner. | Multi-Agent Reinforcement Learning | In Development | [Khalil Sohail](https://github.com/khalil-sohail) |
| [Guess the Secret Word](projects/guess-secret-word) | Discover a hidden word before a browser-local AI search agent. | Semantic Embeddings & Search | In Development | [Mohamed Aqlil](https://github.com/mohamedaqlil) |
| [Hack the AI](projects/hack-the-ai) | Challenge a language model to reveal a protected fictional secret. | Large Language Models & AI Security | Planned | [Abderrahmane Chahid](https://github.com/abchahid) |
| [Pose Challenge](projects/pose-challenge) | Reproduce physical poses evaluated by an AI system. | Computer Vision | Planned | — |
| [Drawing Challenge](projects/drawing-challenge) | Draw objects and challenge an AI to recognize them. | Deep Learning & Image Recognition | Planned | — |
| [Human or AI](projects/human-or-ai) | Distinguish human-created content from AI-generated content. | Classification & Generative AI | Planned | — |
| [AI Fruit Ninja](projects/ai-fruit-ninja) | Slice virtual fruits using hand gestures. | Computer Vision & Hand Tracking | Planned | — |

## Infrastructure

The arcade includes shared components designed to provide a unified experience across its projects.

| Component | Description | Status | Contributors |
|---|---|---|---|
| [Arcade Launcher](launcher) | Centralized interface for discovering and launching arcade experiences. | In Development | [Abderrahmane Chahid](https://github.com/abchahid) |
| [Leaderboard](leaderboard) | Participant registration, score management, and competition rankings. | Available | [Ayoub Soudani](https://github.com/Seraph919) |

**Project statuses:**

- **Playable** — Available to play and explore.
- **In Development** — Actively being developed.
- **Planned** — Proposed for a future release.

Each implemented project is self-contained, with its own documentation, dependencies, configuration, and execution instructions.

## Getting Started

### Prerequisites

- Git
- Project-specific dependencies documented in each project's README.

### Clone the Repository

Clone the repository along with its Git submodules:

```bash
git clone --recurse-submodules https://github.com/1337-Artificial-Intelligence/1337-ai-arcade.git
cd 1337-ai-arcade
```

If the repository was cloned without its submodules, initialize them using:

```bash
git submodule update --init --recursive
```

### Run a Project

Navigate to the desired project directory:

```bash
cd projects/<project-name>
```

Follow the installation, configuration, and execution instructions provided in the corresponding project's `README.md`.

Projects may use different programming languages, frameworks, AI models, and runtime environments.

## Repository Structure

```text
1337-ai-arcade/
├── projects/
│   ├── ai-fruit-ninja/
│   ├── arcade/
│   ├── arcade-launcher/
│   ├── chess-arena/
│   ├── drawing-challenge/
│   ├── ghost-chase/
│   ├── guess-secret-word/
│   ├── hack-the-ai/
│   ├── human-or-ai/
│   ├── pose-challenge/
│   ├── rock-paper-scissors/
│   └── snake-duel/
├── launcher/
├── leaderboard/
├── shared/
├── assets/
├── scripts/
├── LICENSE
└── README.md
```

## Areas of Artificial Intelligence

The arcade explores a growing range of AI disciplines, including reinforcement learning, multi-agent systems, search and optimization, computer vision, deep learning, large language models, semantic embeddings, and generative AI.

These techniques are explored through practical, interactive applications that connect theoretical concepts with real-world implementation.

## Vision

1337 AI Arcade aims to become a continuously evolving, open-source showcase of the 1337 AI Club's work, bringing together artificial intelligence, engineering, education, and entertainment.

The initiative seeks to:

- Showcase the club's projects, experiments, and technical achievements.
- Make artificial intelligence accessible through interactive experiences.
- Encourage experimentation with AI algorithms, models, and architectures.
- Bridge the gap between theoretical concepts and practical applications.
- Promote collaborative learning and open-source development.
- Provide a platform for AI competitions, demonstrations, and educational activities.

## Contributing

Contributions are welcome from anyone interested in artificial intelligence, software engineering, and interactive applications.

Whether you are introducing a new arcade experience, improving an existing project, fixing a bug, or enhancing documentation, your contributions are appreciated.

To contribute:

1. Fork the repository if you do not have write access.
2. Create a development branch with a descriptive name.
3. Implement and test your changes.
4. Document any new dependencies or configuration requirements.
5. Submit a pull request targeting `main`.

All changes must be reviewed and approved before being merged by a maintainer.

### Contribution Guidelines

- Keep changes focused and relevant to the affected project.
- Use clear branch names and descriptive commit messages.
- Keep projects independently installable and executable.
- Document installation, configuration, and usage instructions.
- Test changes before submitting a pull request.
- Never commit credentials, secrets, or unnecessary generated files.
- Respect the licenses of third-party code, models, datasets, and assets.

## Contributors

| Contributor | GitHub | Contributions |
|---|---|---|
| Khalil Sohail | [khalil-sohail](https://github.com/khalil-sohail) | Chess Arena, Snake Duel, Ghost Chase |
| Youssef Ennajar | [yousenna](https://github.com/youssenna) | Rock Paper Scissors |
| Mohamed Aqlil | [mohamedaqlil](https://github.com/mohamedaqlil) | Guess the Secret Word |
| Ayoub Soudani | [Seraph919](https://github.com/Seraph919) | Leaderboard |
| Abderrahmane Chahid | [abchahid](https://github.com/abchahid) | Hack the AI, Arcade Launcher |

## License

This repository is licensed under the [MIT License](LICENSE).

Third-party dependencies, datasets, AI models, assets, and external projects may be subject to their respective licenses.

---

**1337 AI Club — Learn. Build. Experiment.**
