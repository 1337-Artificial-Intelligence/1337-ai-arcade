"""Measure encoder coverage at every decision on matched random and scripted maps."""

import argparse
import json
import random
from collections import Counter
from itertools import groupby

from src.config import Difficulty, create_config
from src.environment import GhostChaseEnvironment
from src.environment import observations as schema
from src.game_modes.controllers import ScriptedGhostController, ScriptedRunnerController


def audit(episodes, seed, legacy=False):
    capacity = 6 if legacy else schema.MAX_OBSTACLES
    rows = []
    for difficulty in Difficulty:
        config = create_config(difficulty)
        controllers = (ScriptedRunnerController(config), ScriptedGhostController(config))
        for policy in ("random", "scripted"):
            env = GhostChaseEnvironment(config, runner_count=1, include_ghost=True)
            counts = [Counter(), Counter()]
            histograms = [Counter(), Counter()]
            for i in range(episodes):
                state = env.reset(seed=seed + i)
                rng = random.Random(seed + i)
                while not state.is_finished:
                    actions = {}
                    for role, agent_id in enumerate(("runner_0", "ghost_0")):
                        obs = env.get_observation(agent_id)
                        actions[agent_id] = (
                            rng.randrange(3)
                            if policy == "random"
                            else controllers[role].select_action(obs)
                        )
                        upcoming = schema.upcoming_obstacles(obs, config)
                        # Include generated sections beyond the encoder's lookahead in
                        # the denominator. Section walls share their leading edge.
                        sections = [
                            list(group)
                            for _, group in groupby(
                                sorted(
                                    (o for o in obs.obstacles if o.right >= obs.entity.left),
                                    key=lambda o: o.left,
                                ),
                                key=lambda o: o.left,
                            )
                        ][:2]
                        visible = set(upcoming[:capacity])
                        c = counts[role]
                        c["decisions"] += 1
                        for j, section in enumerate(sections, 1):
                            c[f"section{j}_present"] += 1
                            c[f"section{j}_incomplete"] += bool(set(section) - visible)
                        n = sum(map(len, sections))
                        histograms[role][n] += 1
                        c["two_sections_over_capacity"] += n > capacity
                        apples = schema.nearby_apples(obs, config)
                        c["apple_candidates"] += len(apples)
                        c["apples_encoded"] += min(schema.MAX_APPLES, len(apples))
                        c["apple_overflow"] += len(apples) > schema.MAX_APPLES
                        c["obstacle_lookahead_overflow"] += len(upcoming) > capacity
                        c["upcoming_apples_omitted"] += sum(
                            any(sec[0].left <= apple.x <= sec[0].right for sec in sections)
                            for apple in apples[schema.MAX_APPLES :]
                        )
                    for _ in range(config.game.ticks_per_decision):
                        state, _ = env.step(actions)
                        if state.is_finished:
                            break
            for role in range(2):
                rows.append(
                    dict(
                        difficulty=difficulty.value,
                        policy=policy,
                        observer=("runner", "ghost")[role],
                        counts=counts[role],
                        two_section_histogram=histograms[role],
                    )
                )
    return dict(
        version=3 if legacy else schema.OBSERVATION_VERSION,
        features=79 if legacy else schema.OBSERVATION_SIZE,
        obstacle_capacity=capacity,
        escape_features=[] if legacy else list(schema.ESCAPE_FEATURES),
        episodes_per_matchup=episodes,
        seed=seed,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--legacy-v3", action="store_true", help="Measure former six-wall encoding")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    print(json.dumps(audit(args.episodes, args.seed, args.legacy_v3), indent=2))


if __name__ == "__main__":
    main()
