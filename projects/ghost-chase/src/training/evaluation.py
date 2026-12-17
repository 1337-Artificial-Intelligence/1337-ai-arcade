"""Compare frozen runner policies on dedicated, paired procedural maps."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from src.agents import DQNAgent, FrozenPolicy
from .curriculum import stages
from src.environment import Action
from src.game_modes.controllers import ScriptedRunnerController
from .runner_env import DIFFICULTIES, evaluation_seeds, make_env
from .metrics import EpisodeMetrics, summarize

BASELINES = ("stay", "up", "down", "random", "scripted")
CONSTANTS = {"stay": Action.STAY, "up": Action.MOVE_UP, "down": Action.MOVE_DOWN}


def evaluate(stage, seeds, policy, overrides=None):
    seeds = tuple(seeds)
    if isinstance(policy, DQNAgent):
        policy = policy.freeze(device=policy.device)
    if not isinstance(policy, str) and not (
        isinstance(policy, FrozenPolicy) and policy.role == "runner"
    ):
        raise ValueError("Evaluation requires a runner policy or named baseline.")
    if isinstance(policy, str) and policy not in BASELINES:
        raise ValueError("Unknown baseline.")
    results = {}
    for difficulty in DIFFICULTIES[stage]:
        rows = []
        for index, seed in enumerate(seeds):
            env = make_env(
                stage, difficulty, index % 2 if stage == "R5" else 0, overrides=overrides
            )
            try:
                obs, _ = env.reset(seed=seed, options={"world_seed": seed})
                rng = random.Random(seed)
                scripted = ScriptedRunnerController(env.config)
                metrics = EpisodeMetrics()
                while True:
                    previous = env.simulation.state
                    if policy == "scripted":
                        action = scripted.select_action(env.simulation.get_observation("runner_0"))
                    elif policy == "random":
                        action = rng.randrange(3)
                    elif isinstance(policy, str):
                        action = CONSTANTS[policy]
                    else:
                        action = policy.select_action(obs)
                    obs, _, terminated, truncated, info = env.step(action)
                    metrics.record(
                        previous, env.simulation.state, env.parallel_env.last_events, action, info
                    )
                    if terminated or truncated:
                        break
                rows.append(
                    metrics.finish(env.config.game.simulation_hz, info["termination_reason"])
                )
            finally:
                env.close()
        results[difficulty] = summarize(rows)
    return results


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=DIFFICULTIES, default="R5")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--curriculum", type=Path, help="Same stage overrides used for training")
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--episodes", type=int, default=24, help="Per difficulty and policy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.threads < 1 or not 1 <= args.episodes <= 2**30 or not (args.policy or args.baselines):
        parser.error("Supply --policy and/or --baselines and positive episode/thread counts.")
    torch.set_num_threads(args.threads)
    policies = {name: name for name in BASELINES} if args.baselines else {}
    if args.policy:
        policies["trained"] = FrozenPolicy.from_checkpoint(
            args.policy, role="runner", device=args.device
        )
    seeds = evaluation_seeds(args.seed, args.episodes, args.split)
    overrides = stages(json.loads(args.curriculum.read_text()) if args.curriculum else {})[
        args.stage
    ].env_overrides
    start = perf_counter()
    result = {
        name: evaluate(args.stage, seeds, policy, overrides) for name, policy in policies.items()
    }
    report = json.dumps(
        dict(
            stage=args.stage,
            split=args.split,
            env_overrides=overrides,
            seeds=seeds,
            results=result,
            duration=perf_counter() - start,
        ),
        indent=2,
        allow_nan=False,
    )
    if args.output:
        args.output.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
