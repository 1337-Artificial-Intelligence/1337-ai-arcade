"""Run reproducible headless policy matchups through the production RL wrapper."""

import argparse
import json
import random
from dataclasses import replace
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from src.config import Difficulty, create_config
from src.environment import Action, Apple, GhostChaseEnvironment, SpeedModifier, Vector2
from src.environment.multi_agent_wrapper import GhostChaseParallelEnv
from src.game_modes.controllers import ScriptedGhostController, ScriptedRunnerController

POLICIES = ("stay", "up", "down", "random", "scripted")
SUITE = [(p, "scripted", 1) for p in POLICIES] + [
    ("random", "scripted", 2),
    ("scripted", "scripted", 2),
    ("scripted", "random", 1),
]


class PursuitMetrics:
    """Pool tick fractions. Pair each crossing with the same runner's return or capture."""

    def __init__(self, hz):
        self.hz = hz
        self.totals = Counter()
        self.reset_episode()

    def reset_episode(self):
        self.pending = {}
        self.last_sign = 0
        self.reversed = False

    def record(self, event):
        end = 1.0 if event.capture_fraction is None else event.capture_fraction
        sign = (event.ghost_vx > 0) - (event.ghost_vx < 0)
        if end > 0:
            direction = {0: "stationary", 1: "forward", -1: "backward"}[sign]
            self.totals[direction] += end / self.hz
            if sign:
                self.totals["changes"] += self.last_sign == -sign
                self.last_sign = sign
            self.reversed |= sign < 0

        for contact in event.overtakes:
            self.pending[contact.object_id] = event.tick - 1 + contact.fraction
            self.totals["overshoots"] += 1
        for contact in (*event.runners_passing_ghost, *event.captures):
            start = self.pending.pop(contact.object_id, None)
            if start is not None:
                self.totals["recoveries"] += 1
                self.totals["latency"] += (event.tick - 1 + contact.fraction - start) / self.hz
        if event.captures and self.reversed:
            self.totals["capture_after_reverse"] += 1

    def report(self):
        t = self.totals
        minutes = (t["forward"] + t["backward"] + t["stationary"]) / 60
        return {
            "forward_seconds": t["forward"],
            "backward_seconds": t["backward"],
            "stationary_seconds": t["stationary"],
            "direction_changes": t["changes"],
            "overshoots": t["overshoots"],
            "overshoots_per_minute": t["overshoots"] / minutes if minutes else 0.0,
            "recoveries": t["recoveries"],
            "recovery_rate": t["recoveries"] / t["overshoots"] if t["overshoots"] else None,
            "mean_recovery_seconds": t["latency"] / t["recoveries"] if t["recoveries"] else None,
            "captures_after_reversing": t["capture_after_reverse"],
        }


def evaluate(difficulty, runner, ghost, runners, episodes, seed, *, swap_slots=False):
    config = create_config(difficulty)
    env = GhostChaseParallelEnv(config, runner_count=runners)
    controllers = (ScriptedRunnerController(config), ScriptedGhostController(config))
    totals, rewards, speeds, captures = (
        Counter(),
        defaultdict(Counter),
        Counter(),
        Counter(),
    )
    pursuit = PursuitMetrics(config.game.simulation_hz)
    durations = []
    minimum = float("inf")
    start = perf_counter()
    for episode in range(episodes):
        env.reset(seed=seed + episode)
        pursuit.reset_episode()
        streams = {a: random.Random(f"{seed + episode}/{a}") for a in env.agents}
        if swap_slots:
            # Exchange spawn position and policy stream as a pair. Preserve the
            # seed, terrain, apple tie RNG, agent IDs and action dispatch order.
            state = env.simulation.state
            a, b = state.runners
            env.simulation._state = replace(state, runners=(
                replace(a, position=b.position), replace(b, position=a.position),
            ))
            streams[a.entity_id], streams[b.entity_id] = streams[b.entity_id], streams[a.entity_id]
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
            for event in env.last_events:
                pursuit.record(event)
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
        "slots_swapped": swap_slots,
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
        **pursuit.report(),
        "reward": {
            a: {k: v / episodes for k, v in c.items()} for a, c in rewards.items()
        },
        "ticks_per_second": totals["ticks"] / elapsed,
        "decisions_per_second": totals["decisions"] / elapsed,
    }


def controlled(difficulty, seed):
    """Exercise shallow, deep and competitive overshoots at ordinary decision cadence."""
    config = create_config(difficulty)
    rows = []
    game, physics = config.game, config.physics
    for scenario in ("live_overtake", "deep_overshoot", "competitive_miss"):
        paired = scenario == "competitive_miss"
        lead = 200.0 if scenario == "deep_overshoot" else -1.0
        sim = GhostChaseEnvironment(config, runner_count=2 if paired else 1)
        state = sim.reset(seed=seed)
        runner = replace(
            state.runners[0], position=Vector2(350, 150),
            penalty=SpeedModifier(physics.obstacle_speed_multiplier, game.seconds_to_ticks(1.5)),
        )
        ghost = replace(
            state.ghost, position=Vector2(runner.x + lead, 360 if paired else 510),
            velocity=Vector2(state.ghost.base_speed * physics.apple_speed_multiplier, 0),
            boost=SpeedModifier(physics.apple_speed_multiplier, game.seconds_to_ticks(1)),
        )
        runners, apples = (runner,), ()
        if paired:
            leader = replace(state.runners[1], position=Vector2(378, 300))
            runners = (runner, leader)
            apples = (Apple(entity_id="drill_apple", position=Vector2(648, 300),
                            radius=physics.apple_radius),)
        sim._state = replace(state, runners=runners, ghost=ghost, obstacles=(), apples=apples)
        controller = ScriptedGhostController(config)
        metrics = PursuitMetrics(game.simulation_hz)
        actions = {r.entity_id: Action.STAY for r in runners}
        # Deliberately miss the first vertical interception in the paired drill.
        delay = game.seconds_to_ticks(4 / 3) if paired else 0
        while not sim.is_terminated():
            if sim.state.tick % game.ticks_per_decision == 0:
                actions[ghost.entity_id] = (
                    controller.select_action(sim.get_observation(ghost.entity_id))
                    if sim.state.tick >= delay else Action.STAY
                )
            state, event = sim.step(actions)
            metrics.record(event)
            if state.tick >= config.game.seconds_to_ticks(5):
                break
        captured = bool(state.result and runner.entity_id in state.result.captured_runner_ids)
        fraction = 1.0 if event.capture_fraction is None else event.capture_fraction
        elapsed = (state.tick - 1 + fraction) / state.simulation_hz
        rows.append({"scenario": scenario, "difficulty": difficulty, "seed": seed,
                     "initial_ghost_lead": lead, "captured": captured, "elapsed_seconds": elapsed,
                     **metrics.report()})
    return rows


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
    mode.add_argument("--controlled", action="store_true", help="run forced overshoot scenarios")
    mode.add_argument(
        "--throughput",
        action="store_true",
        help="benchmark raw and wrapped random play",
    )
    parser.add_argument("--runner", choices=POLICIES, default="scripted")
    parser.add_argument("--ghost", choices=POLICIES, default="scripted")
    parser.add_argument("--runners", type=int, choices=(1, 2), default=1)
    parser.add_argument("--swap-slots", action="store_true",
                        help="exchange paired runners’ spawns and policy RNG streams")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.swap_slots and (args.runners != 2 or args.suite or args.throughput or args.controlled):
        parser.error("--swap-slots requires a single matchup with --runners 2")
    difficulties = list(Difficulty) if args.difficulty == "all" else [args.difficulty]
    if args.controlled:
        rows = [row for d in difficulties for i in range(args.episodes)
                for row in controlled(d, args.seed + i)]
    elif args.throughput:
        rows = [
            row
            for d in difficulties
            for row in throughput(d, args.runners, args.episodes, args.seed)
        ]
    else:
        matchups = SUITE if args.suite else [(args.runner, args.ghost, args.runners)]
        rows = [
            evaluate(d, r, g, n, args.episodes, args.seed, swap_slots=args.swap_slots)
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
