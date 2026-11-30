## Project Rules

To maintain a clean, stable, and collaborative repository, all contributors must follow these rules:

- Never push directly to `main`.
- Never force-push to `main`.
- Always work on a separate development branch.
- Use clear and descriptive branch names and commit messages.
- Submit changes through a pull request targeting `main`.
- Request a review and wait for approval before merging.
- Only designated maintainers should merge pull requests into `main`.
- Coordinate with other members working on the same project to avoid conflicts and duplicated work.
- Keep your branch up to date with the latest changes from `main`.
- Never commit credentials, API keys, secrets, or unnecessary generated files.
- Document your project's dependencies, installation process, and execution instructions in its `README.md`.

## Contribution Workflow

Contributors can work directly on development branches if they have write access, or through their own private forks.

### 1. Fork the Repository

- Open the original repository on GitHub.
- Click **Fork** in the top-right corner.
- Select your personal GitHub account.
- Click **Create fork**.

### 2. Clone Your Fork

```bash
git clone git@github.com:YOUR_USERNAME/1337-ai-arcade.git
cd 1337-ai-arcade
```

### 3. Configure the Upstream Repository

Connect your fork to the original club repository:

```bash
git remote add upstream git@github.com:1337-Artificial-Intelligence/1337-ai-arcade.git
```

### 4. Create a Development Branch

```bash
git switch -c feature/project-name
```

Use descriptive branch names, such as:

- `feature/Flappy-Bird`
- `feature/leaderboard/admin-dashboard`
- `fix/Hack-The-Ai/prompt`
- `docs/project-assignments`

### 5. Implement and Commit Your Changes

```bash
git add .
git commit -m "feat: implement project functionality"
```

### 6. Push Your Branch

```bash
git push -u origin feature/project-name
```

### 7. Open a Pull Request

- Open your fork on GitHub.
- Create a new pull request.
- Select the original club repository as the base repository.
- Select `main` as the base branch.
- Select your development branch as the compare branch.
- Provide a clear title and description of your changes.
- Request a review from a maintainer.
- Address any requested changes and wait for approval.

### 8. Keep Your Fork Updated

Regularly synchronize your fork with the original repository:

```bash
git switch main
git pull --ff-only upstream main
git push origin main
```

You can also use the **Sync fork** option on GitHub.

## Collaboration Guidelines

Multiple members are welcome to work on the same project. Coordinate responsibilities, communicate progress, and avoid making unrelated changes to other projects without consulting their contributors.

If you have a new project idea you'd like to implement, add it to the Project Assignments table and create a corresponding directory under `projects/`.


# Project Assignments

Club members interested in working on a project should add
full name and/or login to the corresponding row.

Multiple members may work on the same project, and members
may contribute to more than one project.

If you have a new project idea you'd like to implement, add it to the table below and create a corresponding directory under `projects/`.

| Project | Full name | login | Status |
|---|---|---|---|
| Chess Arena | khalil sohail | ksohail- | Testing |
| Snake Duel | khalil sohail | ksohail- | Testing |
| Pose Challenge | — | — | Planned |
| Drawing Challenge | — | — | Planned |
| Hack the AI | — | — | Planned |
| Flappy Bird | khalil sohail | ksohail- | Planned |
| Human or AI | — | — | Planned |
| AI Fruit Ninja | — | — | Planned |
| Arcade Launcher | khalil sohail | ksohail- | Planned |
| Leaderboard | khalil sohail | ksohail- | Planned |

## Project Status

- **Planned:** Project has been proposed.
- **In Progress:** Active development has started.
- **Testing:** Core functionality is ready for testing.
- **Ready:** Project is ready for the event.
- **On Hold:** Development is temporarily paused.

# 1337 AI Arcade

> Beat the Machine.

1337 AI Arcade is a collaborative collection of interactive
AI-powered games, experiments, and challenges developed by
members of the 1337 AI Club.

Originally created for the Club Fair, the initiative aims to
make artificial intelligence accessible, entertaining, and
interactive through hands-on experiences.

Participants can compete against AI agents, interact with
intelligent systems, and discover different fields of
artificial intelligence.

## Projects

| Project | Description | AI Domain |
|---|---|---|
| [Chess Arena](projects/chess-arena) | Challenge a chess engine | Search & Optimization |
| [Snake Duel](projects/snake-duel) | Compete against a trained Snake agent | Reinforcement Learning |
| [Pose Challenge](projects/pose-challenge) | Reproduce poses evaluated by AI | Computer Vision |
| [Drawing Challenge](projects/drawing-challenge) | Draw objects for an AI to recognize | Deep Learning |
| [Hack the AI](projects/hack-the-ai) | Challenge an AI to reveal a fictional secret | LLMs & AI Security |
| [Flappy Bird](projects/flappy-bird) | Compete against an AI-trained bird | Reinforcement Learning & Neuroevolution |
| [Human or AI](projects/human-or-ai) | Distinguish authentic content from AI-generated content | Classification & Generative AI |
| [AI Fruit Ninja](projects/ai-fruit-ninja) | Slice virtual fruits using hand gestures | Computer Vision & Hand Tracking |

## Infrastructure

| Component | Description |
|---|---|
| [Arcade Launcher](launcher) | Centralized interface for accessing arcade projects |
| [Leaderboard](leaderboard) | Participant registration, scoring, and competition rankings |

## Repository Structure

```text
1337-ai-arcade/
├── projects/
│   ├── chess-arena/
│   ├── snake-duel/
│   ├── pose-challenge/
│   ├── drawing-challenge/
│   ├── hack-the-ai/
│   ├── flappy-bird/
│   ├── human-or-ai/
│   └── ai-fruit-ninja/
├── launcher/
├── leaderboard/
├── shared/
├── assets/
├── scripts/
├── LICENSE
└── README.md
```

## Vision

Beyond the Club Fair, 1337 AI Arcade aims to become an
evolving AI playground where club members can:

- Experiment with different AI techniques and architectures.
- Develop interactive and entertaining AI applications.
- Collaborate on educational and experimental projects.
- Introduce newcomers to artificial intelligence.
- Organize competitions, demonstrations, and challenges.

## Contributors

| Contributor | GitHub | Contributions |
|---|---|---|
| | | |

## Contributing

All 1337 AI Club members are welcome to contribute.

To start contributing:

1. Choose an existing project or propose a new one.
2. Add your name to the Project Assignments table.
3. Read the corresponding project README.
4. Coordinate with other members working on the same project.
5. Create a development branch.
6. Submit your changes through a pull request.

Each project is independently maintained and may use its
own programming languages, frameworks, dependencies,
and AI models.

New projects, improvements, experiments, documentation,
and bug fixes are encouraged.

## License

This repository is licensed under the [MIT License](LICENSE).

Third-party dependencies, datasets, models, and imported
projects may be subject to their own licenses.
