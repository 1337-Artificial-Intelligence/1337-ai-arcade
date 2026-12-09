# Project Rules

To maintain a clean, stable, and collaborative repository, all contributors must follow these rules:

- Never push directly to `main` (except the `Project Assignments` part in the README).
- Never force-push to `main`.
- Always work on a separate development branch.
- Use clear and descriptive branch names and commit messages.
- Submit changes through a pull request targeting `main`.
- Request a review and wait for approval.
- Only designated maintainers are allowed to merge pull requests into `main`.
- Coordinate with members working on the same project to avoid conflicts and duplicated work.
- Keep your development branch up to date with the latest changes from `main`.
- Never commit credentials, API keys, secrets, or unnecessary generated files.
- Document your project's dependencies, installation process, and execution instructions in its `README.md`.

## Contribution Workflow

All contributors work directly within the shared repository using separate development branches. Forking the repository is not required.

### 1. Clone the Repository

Once you have accepted the repository invitation, clone it using SSH:

```bash
git clone --recurse-submodules git@github.com:1337-Artificial-Intelligence/1337-ai-arcade.git
cd 1337-ai-arcade
```

### 2. Create a Development Branch

Make sure your local `main` branch is up to date before creating a new branch:

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/project-name
```

Use descriptive, lowercase branch names, such as:

- `feature/flappy-bird`
- `feature/leaderboard/admin-dashboard`
- `fix/hack-the-ai/prompt`
- `docs/project-assignments`

If a development branch already exists for your task, coordinate with its contributors before creating another one.

To work on an existing branch:

```bash
git fetch origin
git switch --track origin/feature/project-name
```

### 3. Implement and Commit Your Changes

Work within the directory corresponding to your project.

```bash
git add projects/project-name/
git commit -m "feat: implement project functionality"
```

Keep commits focused, meaningful, and related to the task being implemented.

### 4. Push Your Development Branch

```bash
git push -u origin feature/project-name
```

For subsequent commits on the same branch:

```bash
git push
```

### 5. Keep Your Branch Updated

Regularly synchronize your development branch with the latest changes from `main`:

```bash
git fetch origin
git merge origin/main
```

Resolve any merge conflicts before continuing development or submitting a pull request.

### 6. Open a Pull Request

Once your changes are ready for review:

- Open the repository on GitHub.
- Navigate to **Pull requests** and click **New pull request**.
- Select `main` as the base branch.
- Select your development branch as the compare branch.
- Provide a clear title and description of your changes.
- Request a review from a maintainer.
- Address any requested changes.
- Wait for a designated maintainer to approve and merge your pull request.

Do not merge your own pull request into `main`.

### 7. Synchronize After Merging

Once your pull request has been merged, update your local repository:

```bash
git switch main
git pull --ff-only origin main
```

If your development branch is no longer needed and is not being used by other contributors, you may delete it.

## Collaboration Guidelines

Multiple members are welcome to work on the same project.

- Add your name to the **Project Assignments** table before starting development.
- Coordinate responsibilities and communicate progress with your teammates.
- Use shared development branches or separate task-specific branches depending on your team's needs.
- Avoid modifying unrelated projects without consulting their contributors.
- Keep project-specific dependencies, configurations, models, and assets within their respective project directories.
- Ensure your project can be installed and executed independently.
- Test your changes before submitting a pull request.

If you have a new project idea you'd like to implement, add it to the **Project Assignments** table and create a corresponding directory under `projects/` with a `README.md` describing the idea, its objectives, and how it is expected to work.

## Project Assignments

Club members interested in working on a project should add
full name and/or login to the corresponding row.

Multiple members may work on the same project, and members
may contribute to more than one project.

If you have a new project idea you'd like to implement, add it to the table below and create a corresponding directory under `projects/`.

| Project | Full name | login | Status |
|---|---|---|---|
| Chess Arena | khalil sohail | ksohail- | Testing |
| Snake Duel | khalil sohail | ksohail- | Ready |
| Pose Challenge | — | — | Planned |
| Drawing Challenge | — | — | Planned |
| Hack the AI | Abderrahmane Chahid | abchahid | Planned |
| Flappy Bird | khalil sohail | ksohail- | Planned |
| Human or AI | — | — | Planned |
| AI Fruit Ninja | — | — | Planned |
| Arcade Launcher | — | — | Planned |
| Leaderboard | ayoub soudani | asoudani | Testing |
| Rock, Paper, Scissors | Youssef Ennajar | yousenna | Planned |
| Guess the Secret Word | Mohamed Aqlil | [mohamedaqlil](https://github.com/mohamedaqlil) | Testing |

### Project Status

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
| [Guess the Secret Word](projects/guess-secret-word) | Find the hidden word before a browser-local search agent; see its README for setup and AI details | Semantic Embeddings & Search |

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
│   ├── ai-fruit-ninja/
│   └── guess-secret-word/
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
| Mohamed Aqlil | [mohamedaqlil](https://github.com/mohamedaqlil) | Guess the Secret Word — Human vs AI |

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


git submodule add \
    https://github.com/khalil-sohail/BitBoard.git \
    projects/chess-arena/source

git submodule add \
    https://github.com/khalil-sohail/Learn2Slither.git \
    projects/snake-duel/source


git -C projects/chess-arena/source switch -c club-fair
git -C projects/chess-arena/source push -u origin club-fair

git submodule set-url projects/snake-duel/source \
    git@github.com:khalil-sohail/Learn2Slither.git
git submodule set-url projects/chess-arena/source \
    git@github.com:khalil-sohail/chess-engine.git
