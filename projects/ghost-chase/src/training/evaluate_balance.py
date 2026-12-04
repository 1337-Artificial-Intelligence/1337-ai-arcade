"""Run reproducible headless policy matchups through the production RL wrapper."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from src.config import Difficulty, create_config
from src.environment import Action, GhostChaseEnvironment
from src.environment.multi_agent_wrapper import GhostChaseParallelEnv
from src.game_modes.controllers import ScriptedGhostController, ScriptedRunnerController

POLICIES = ("stay", "up", "down", "random", "scripted")
SUITE = [(p, "scripted", 1) for p in POLICIES] + [
    ("random", "scripted", 2),
    ("scripted", "scripted", 2),
    ("scripted", "random", 1),
]


def evaluate(difficulty, runner, ghost, runners, episodes, seed):
    config = create_config(difficulty)
    env = GhostChaseParallelEnv(config, runner_count=runners)
    controllers = (ScriptedRunnerController(config), ScriptedGhostController(config))
    totals, rewards, speeds, captures = (
        Counter(),
        defaultdict(Counter),
        Counter(),
        Counter(),
    )
    durations = []
    minimum = float("inf")
    start = perf_counter()
    for episode in range(episodes):
        env.reset(seed=seed + episode)
        streams = {a: random.Random(f"{seed + episode}/{a}") for a in env.agents}
        while env.agents:
            previous = env.simulation.state
            actions = {}
            for a in env.agents:
                is_ghost = a.startswith("ghost")
                policy = ghost if is_ghost else runner
                if policy == "scripted":
                    actions[a] = controllers[is_ghost].select_action(
                        env.simulation.get_observation(a)
                    )
                elif policy == "random":
                    actions[a] = streams[a].randrange(3)
                else:
                    actions[a] = {
                        "stay": Action.STAY,
                        "up": Action.MOVE_UP,
                        "down": Action.MOVE_DOWN,
                    }[policy]
            _, _, _, _, infos = env.step(actions)
            state = env.simulation.state
            ticks = state.tick - previous.tick
            totals["ticks"] += ticks
            totals["decisions"] += 1
            for entity in (*state.runners, state.ghost):
                a = entity.entity_id
                speeds[a] += (
                    entity.x
                    - (
                        previous.ghost
                        if a.startswith("ghost")
                        else previous.get_runner(a)
                    ).x
                )
                rewards[a].update(infos[a]["reward_breakdown"])
                totals[f"apples_{a}"] += infos[a]["apples_collected"]
                totals[f"hits_{a}"] += infos[a]["obstacles_hit"]
            distances = [
                r.position.distance_to(state.ghost.position) for r in state.runners
            ]
            totals["distance"] += mean(distances) * ticks
            minimum = min(minimum, *distances)
            if hasattr(env.last_events[0], "runners_overtaken"):
                for event in env.last_events:
                    totals["overshoots"] += event.runners_overtaken
                    totals["recoveries"] += event.recovery_started
                    totals["recovery_ticks"] += event.recovery_tick_fraction
            else:
                # M07 snapshots support decision-boundary measurements only.
                was_ahead = all(previous.ghost.x > r.x for r in previous.runners)
                now_ahead = all(state.ghost.x > r.x for r in state.runners)
                totals["overshoots"] += now_ahead and not was_ahead
        durations.append(state.elapsed_seconds)
        captures.update(state.result.captured_runner_ids)
        totals["captures"] += bool(state.result.captured_runner_ids)
    elapsed = perf_counter() - start
    seconds = sum(durations)
    return {
        "difficulty": difficulty,
        "runner": runner,
        "ghost": ghost,
        "runners": runners,
        "episodes": episodes,
        "seed": seed,
        "capture": totals["captures"] / episodes,
        "timeout": 1 - totals["captures"] / episodes,
        "survival_mean": mean(durations),
        "survival_median": median(durations),
        "capture_by_runner": {
            a: captures[a] / episodes for a in speeds if a.startswith("runner")
        },
        "per_minute": {
            k: v * 60 / seconds
            for k, v in totals.items()
            if k.startswith(("hits_", "apples_"))
        },
        "speed": {k: v / seconds for k, v in speeds.items()},
        "distance_mean": totals["distance"] / totals["ticks"],
        "distance_min": minimum,
        "overshoots": totals["overshoots"],
        "recoveries": totals["recoveries"],
        "recovery_seconds": totals["recovery_ticks"] / config.game.simulation_hz,
        "reward": {
            a: {k: v / episodes for k, v in c.items()} for a, c in rewards.items()
        },
        "ticks_per_second": totals["ticks"] / elapsed,
        "decisions_per_second": totals["decisions"] / elapsed,
    }


def throughput(difficulty, runners, episodes, seed):
    """Time raw and RL entry points with identical simultaneous random actions."""
    config = create_config(difficulty)
    rows = []
    for wrapped in (False, True):
        wrapper = (
            GhostChaseParallelEnv(config, runner_count=runners) if wrapped else None
        )
        sim = (
            wrapper.simulation
            if wrapped
            else GhostChaseEnvironment(config, runner_count=runners)
        )
        ticks = decisions = captures = 0
        start = perf_counter()
        for i in range(episodes):
            (wrapper or sim).reset(seed=seed + i)
            rng = random.Random(seed + i)
            ids = sim.active_entity_ids
            while not sim.is_terminated():
                actions = {a: rng.randrange(3) for a in ids}
                if wrapped:
                    wrapper.step(actions)
                else:
                    for _ in range(config.game.ticks_per_decision):
                        sim.step(actions)
                        if sim.is_terminated():
                            break
                decisions += 1
            ticks += sim.state.tick
            captures += bool(sim.state.result.captured_runner_ids)
        elapsed = perf_counter() - start
        rows.append(
            {
                "mode": "parallel" if wrapped else "raw",
                "difficulty": difficulty,
                "runners": runners,
                "episodes": episodes,
                "seed": seed,
                "ticks": ticks,
                "captures": captures,
                "ticks_per_second": ticks / elapsed,
                "decisions_per_second": decisions / elapsed,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", choices=["all", *Difficulty], default="normal")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--suite", action="store_true")
    mode.add_argument(
        "--throughput",
        action="store_true",
        help="benchmark raw and wrapped random play",
    )
    parser.add_argument("--runner", choices=POLICIES, default="scripted")
    parser.add_argument("--ghost", choices=POLICIES, default="scripted")
    parser.add_argument("--runners", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    difficulties = list(Difficulty) if args.difficulty == "all" else [args.difficulty]
    if args.throughput:
        rows = [
            row
            for d in difficulties
            for row in throughput(d, args.runners, args.episodes, args.seed)
        ]
    else:
        matchups = SUITE if args.suite else [(args.runner, args.ghost, args.runners)]
        rows = [
            evaluate(d, r, g, n, args.episodes, args.seed)
            for d in difficulties
            for r, g, n in matchups
        ]
    report = json.dumps(rows, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
