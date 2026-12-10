"""Measure production simulation, wrappers, CPU inference and one-learner rollouts."""
import argparse
import json
from dataclasses import replace
from statistics import median
from time import perf_counter

import numpy as np
import torch

from src.agents.dqn import DQNAgent, FrozenPolicy
from src.environment import GhostChaseEnvironment
from src.environment.multi_agent_wrapper import GhostChaseParallelEnv, GhostChaseSingleAgentEnv
from src.environment.observations import OBSERVATION_SIZE
from src.training.experiment import load
from src.training.policies import snapshot


def steps_per_second(env, steps, parallel):
    samples = []
    for _ in range(3):
        env.reset(seed=42)
        start = perf_counter()
        actions = dict(runner_0=1, runner_1=1, ghost_0=1)
        for _ in range(steps):
            result = env.step(actions)
            finished = not env.agents if parallel else result[0].is_finished
            if finished:
                env.reset(seed=42)
                actions = dict(runner_0=1, runner_1=1, ghost_0=1)
            elif parallel and len(env.agents) != len(actions):
                actions = {key: 1 for key in env.agents}
            elif not parallel and getattr(result[0], "door", None):
                actions = {key: 1 for key in env.active_entity_ids}
        samples.append(steps / (perf_counter() - start))
    return median(samples)


def learn(exp, paths, role, runner_count, steps):
    cfg = exp.config
    settings = replace(getattr(exp, role), warmup_steps=128, replay_capacity=4096)
    agent = DQNAgent(role=role, config=cfg, device=exp.training.device, settings=settings, seed=37)
    agent.restore(snapshot(paths[role], role), resume=False)
    learner = role + "_0"
    rivals = {}
    for key in ("runner_0", "ghost_0", *(("runner_1",) if runner_count == 2 else ())):
        if key != learner:
            other = key.split("_")[0]
            rivals[key] = FrozenPolicy.from_checkpoint(paths[other], role=other, config=cfg)
    env = GhostChaseSingleAgentEnv(cfg, learner_id=learner, runner_count=runner_count, include_ghost=True, opponents=rivals)
    episodes = 0
    start = perf_counter()
    while agent.decisions < steps:
        obs, _ = env.reset(seed=123 + episodes)
        episodes += 1
        while agent.decisions < steps:
            action = agent.select_action(obs)
            nxt, reward, done, cut, _ = env.step(action)
            agent.observe(obs, action, reward, nxt, done, cut)
            obs = nxt
            if done or cut:
                break
    return dict(decisions_s=steps/(perf_counter()-start), updates=agent.updates, episodes=episodes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/club-fair.toml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--duration", type=int)
    for role in ("runner", "ghost"):
        p.add_argument("--"+role+"-weights", default=f"models/release/{role}.pt")
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive.")
    overrides = [("training.device", args.device), ("training.threads", args.threads)]
    if args.duration is not None:
        overrides.append(("environment.match_duration_seconds", args.duration))
    exp = load(args.config, overrides)
    torch.set_num_threads(args.threads)
    cfg = exp.config
    paths = {role: getattr(args, role+"_weights") for role in ("runner", "ghost")}
    report = dict(threads=args.threads, learner_device=args.device, challenge_seconds=cfg.game.match_duration_seconds)
    report["raw_ticks_s"] = steps_per_second(GhostChaseEnvironment(cfg), 8*args.steps, False)
    report["wrapped_decisions_s"] = steps_per_second(GhostChaseParallelEnv(cfg), 2*args.steps, True)
    model = FrozenPolicy.from_checkpoint(paths["runner"], role="runner", config=cfg)
    x = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    runs = []
    for _ in range(3):
        start = perf_counter()
        for _ in range(5000):
            model.q_values(x)
        runs.append(1e6*(perf_counter()-start)/5000)
    report["cpu_inference_us"] = median(runs)
    report["training"] = {
        f"{mode}_{role}": learn(exp, paths, role, count, args.steps)
        for mode, count in (("solo", 1), ("competitive", 2)) for role in ("runner", "ghost")
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
