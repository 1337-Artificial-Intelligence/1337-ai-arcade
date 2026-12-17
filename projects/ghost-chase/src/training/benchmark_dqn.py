"""Measure DQN microbenchmarks and optionally runner rollouts with the real simulator."""

from __future__ import annotations

import argparse
import time
import resource
from dataclasses import replace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--observation-size",
        type=int,
        default=None,
        help="Override for standalone synthetic tests.",
    )
    parser.add_argument("--environment", action="store_true", help="Also time headless R1 rollouts")
    args = parser.parse_args()
    if args.environment and args.observation_size is not None:
        parser.error("Real rollouts require the current observation contract.")
    if args.steps <= 0 or args.threads <= 0:
        parser.error("steps and threads must be positive")
    import numpy as np
    import torch
    from src.agents import DQNSettings, RunnerAgent

    torch.set_num_threads(args.threads)
    settings = replace(DQNSettings(), warmup_steps=128, epsilon_start=0.1, epsilon_min=0.1)
    schema = (
        {}
        if args.observation_size is None
        else dict(observation_size=args.observation_size, observation_version=1)
    )
    agent = RunnerAgent(settings=settings, device=args.device, **schema)
    rng = np.random.default_rng(42)
    data = rng.uniform(-1.0, 1.0, (args.steps + 1, agent.observation_size)).astype(np.float32)

    def synchronize():
        if agent.device.type == "cuda":
            torch.cuda.synchronize(agent.device)

    for i in range(256):
        x = data[i % len(data)]
        agent.observe(x, agent.select_action(x), 0.0, x, False)
    synchronize()
    start = time.perf_counter()
    for x in data[:-1]:
        agent.select_action(x, explore=False)
    synchronize()
    inference_seconds = time.perf_counter() - start
    batch = np.resize(data, (settings.batch_size, agent.observation_size))
    batches = max(50, args.steps // settings.batch_size)
    start = time.perf_counter()
    for _ in range(batches):
        agent.select_actions(batch, explore=False)
    synchronize()
    batch_rate = batches * settings.batch_size / (time.perf_counter() - start)
    start = time.perf_counter()
    for _ in range(args.steps):
        agent.replay.sample(settings.batch_size, agent.device)
    synchronize()
    sample_rate = args.steps / (time.perf_counter() - start)
    updates_before = agent.updates
    synchronize()
    start = time.perf_counter()
    for i in range(args.steps):
        x = data[i]
        agent.observe(x, agent.select_action(x), float(i % 3 - 1), data[i + 1], i % 30 == 0)
    synchronize()
    seconds = time.perf_counter() - start
    print(f"Device: {agent.device} | Torch: {torch.__version__} | CPU threads: {args.threads}")
    print(
        f"Input: {agent.observation_size} | Network parameters: {sum(p.numel() for p in agent.online.parameters()):,}"
    )
    print(f"Greedy inference: {args.steps / inference_seconds:,.0f} actions/s")
    print(f"Training: {args.steps / seconds:,.0f} transitions/s")
    print(f"Optimizer updates: {(agent.updates - updates_before) / seconds:,.0f}/s")
    print(f"Batched inference ({settings.batch_size}): {batch_rate:,.0f} actions/s")
    print(f"Replay sampling ({settings.batch_size}): {sample_rate:,.0f} batches/s")
    print(f"Process peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB")
    if agent.device.type == "cuda":
        print(
            f"{torch.cuda.get_device_name(agent.device)}: {torch.cuda.max_memory_allocated(agent.device) / 2**20:.1f} MiB peak tensor allocation"
        )
    if args.environment:
        from .metrics import EpisodeMetrics
        from .runner_env import make_env
        from .trainer import train_episode

        with_steps = RunnerAgent(settings=settings, device=args.device, seed=42)
        start = time.perf_counter()
        episode = 0
        while with_steps.decisions < args.steps:
            env = make_env("R1", "easy", max_decisions=args.steps - with_steps.decisions)
            try:
                train_episode(env, with_steps, episode, EpisodeMetrics())
            finally:
                env.close()
            episode += 1
        synchronize()
        seconds = time.perf_counter() - start
        print(
            f"R1 Gym + DQN: {args.steps / seconds:,.0f} decisions/s | {with_steps.updates / seconds:,.0f} updates/s"
        )
        start = time.perf_counter()
        decisions = episode = 0
        while decisions < args.steps:
            env = make_env("R1", "easy", max_decisions=args.steps - decisions)
            try:
                env.reset(seed=episode, options={"world_seed": episode})
                while True:
                    _, _, term, trunc, _ = env.step(1)
                    decisions += 1
                    if term or trunc:
                        break
            finally:
                env.close()
            episode += 1
        print(
            f"R1 Gym + stationary runner: {decisions / (time.perf_counter() - start):,.0f} decisions/s"
        )


if __name__ == "__main__":
    main()
