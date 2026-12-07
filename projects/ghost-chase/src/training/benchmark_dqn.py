"""Synthetic DQN benchmark: inference and optimization, excluding simulation."""
from __future__ import annotations

import argparse
import time
from dataclasses import replace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu')
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--observation-size', type=int, default=None, help='Override for standalone synthetic tests.')
    args = parser.parse_args()
    if args.steps <= 0 or args.threads <= 0:
        parser.error('steps and threads must be positive')
    import numpy as np
    import torch
    from src.agents import DQNSettings, RunnerAgent
    torch.set_num_threads(args.threads)
    settings = replace(DQNSettings(), warmup_steps=128, epsilon_start=.1, epsilon_min=.1)
    schema = {} if args.observation_size is None else dict(observation_size=args.observation_size, observation_version=3)
    agent = RunnerAgent(settings=settings, device=args.device, **schema)
    rng = np.random.default_rng(42)
    data = rng.uniform(-1., 1., (args.steps + 1, agent.observation_size)).astype(np.float32)
    def synchronize():
        if agent.device.type == 'cuda':
            torch.cuda.synchronize(agent.device)
    for i in range(256):
        x = data[i % len(data)]
        agent.observe(x, agent.select_action(x), 0., x, False)
    synchronize()
    start = time.perf_counter()
    for x in data[:-1]:
        agent.select_action(x, explore=False)
    synchronize()
    inference_seconds = time.perf_counter() - start
    updates_before = agent.updates
    synchronize()
    start = time.perf_counter()
    for i in range(args.steps):
        x = data[i]
        agent.observe(x, agent.select_action(x), float(i % 3 - 1), data[i+1], i % 30 == 0)
    synchronize()
    seconds = time.perf_counter() - start
    print(f'Device: {agent.device} | Torch: {torch.__version__} | CPU threads: {args.threads}')
    print(f'Input: {agent.observation_size} | Network parameters: {sum(p.numel() for p in agent.online.parameters()):,}')
    print(f'Greedy inference: {args.steps / inference_seconds:,.0f} actions/s')
    print(f'Training: {args.steps / seconds:,.0f} transitions/s')
    print(f'Optimizer updates: {(agent.updates - updates_before) / seconds:,.0f}/s')
    print('Synthetic benchmark only; excludes environment, observations and opponent inference.')


if __name__ == '__main__':
    main()
