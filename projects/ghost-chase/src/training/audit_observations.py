"""Audit whether obstacle capacity can represent the next two geometric sections."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import groupby


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=16, help='Per difficulty.')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error('episodes must be positive')
    from src.config import Difficulty, create_config
    from src.environment import GhostChaseEnvironment
    from src.environment.observations import MAX_OBSTACLES, OBSERVATION_SIZE, OBSERVATION_VERSION
    from src.game_modes.controllers import ScriptedGhostController, ScriptedRunnerController
    reports = {}
    for difficulty in Difficulty:
        config = create_config(difficulty)
        counts = Counter()
        histogram = Counter()
        env = GhostChaseEnvironment(config, runner_count=2, include_ghost=True)
        runner = ScriptedRunnerController(config)
        ghost = ScriptedGhostController(config)
        for episode in range(args.episodes):
            state = env.reset(seed=args.seed + episode)
            while not state.is_finished:
                actions = {}
                for agent_id in env.active_entity_ids:
                    obs = env.get_observation(agent_id)
                    entity = obs.entity
                    actions[agent_id] = (ghost if agent_id == 'ghost_0' else runner).select_action(obs)
                    if agent_id == 'ghost_0':
                        continue
                    upcoming = sorted((o for o in obs.obstacles if o.right >= entity.left),
                                      key=lambda o: (o.left, o.top))
                    sections = [list(group) for _, group in groupby(upcoming, key=lambda o: o.left)][:2]
                    if not sections:
                        continue
                    all_two = [o for section in sections for o in section]
                    visible = [o for o in all_two if o.left <= entity.x + config.world.generation_lookahead]
                    counts['samples'] += 1
                    counts['two_sections_present'] += int(len(sections) == 2)
                    counts['first_section_over_capacity'] += int(len(sections[0]) > MAX_OBSTACLES)
                    counts['two_sections_over_capacity'] += int(len(all_two) > MAX_OBSTACLES)
                    counts['within_lookahead_over_capacity'] += int(len(visible) > MAX_OBSTACLES)
                    counts['lookahead_excludes_geometry'] += int(len(visible) < len(all_two))
                    histogram[len(all_two)] += 1
                for _ in range(config.game.ticks_per_decision):
                    state, _ = env.step(actions)
                    if state.is_finished:
                        break
        samples = counts['samples']
        reports[difficulty.value] = dict(counts=counts, obstacle_count_histogram=histogram,
            over_capacity_pct=100 * counts['two_sections_over_capacity'] / max(1, samples),
            max_obstacles_in_two_sections=max(histogram, default=0))
    print(json.dumps(dict(observation_version=OBSERVATION_VERSION, observation_size=OBSERVATION_SIZE,
                          obstacle_capacity=MAX_OBSTACLES, episodes_per_difficulty=args.episodes,
                          seed=args.seed, results=reports), indent=2))
    print('Geometric estimate: sections grouped by obstacle left edge; compare with actual encoder ordering.')
    print('If full first/second sections are often missing, increase capacity and bump schema version before training.')


if __name__ == '__main__':
    main()
