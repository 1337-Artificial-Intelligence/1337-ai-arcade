"""Calibrate executed-action Q against discounted returns under a specified continuation policy."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from src.environment.multi_agent_wrapper import GhostChaseSingleAgentEnv
from .experiment import load
from .fair_trainer import json_file
from .policies import controller, snapshot
from .runner_env import evaluation_seeds


def distribution(values):
    x = np.asarray(values, dtype=float)
    return dict(mean=float(x.mean()), min=float(x.min()), p05=float(np.quantile(x, .05)),
                median=float(np.median(x)), p95=float(np.quantile(x, .95)), max=float(x.max()))


def returns_to_go(rewards, gamma):
    total = 0.
    result = []
    for reward in reversed(rewards):
        total = reward + gamma * total
        result.append(total)
    return result[::-1]


def trajectory(config, policy, role, seed, scenario, gamma, epsilon=0.0):
    practice = scenario.startswith("gate")
    chase = scenario not in ("gate", "gate-varied", "navigation", "apples") or role == "ghost"
    if scenario == "navigation":
        config = replace(config, world=replace(config.world, apple_probability=0))
    strength = {"weak": .25, "moderate": .5}.get(scenario, 1.)
    rival = "ghost" if role == "runner" else "runner"
    rivals = {rival + "_0": controller("scripted", rival, config, seed + 1, strength=strength)} if chase else {}
    learner = role + "_0"
    env = GhostChaseSingleAgentEnv(config, learner_id=learner, include_ghost=chase, opponents=rivals)
    obs, reset = env.reset(seed=seed, options={"world_seed": seed, "gate_practice": practice, "varied_gate": scenario=="gate-varied"})
    rng = np.random.default_rng(seed)
    rewards, predictions = [], []
    breakdown, actions = Counter(), [0, 0, 0]
    distance = hits = apples = 0
    initial = env.simulation.state
    arrived = bool(role == "runner" and initial.door and initial.get_runner(learner).x >= initial.door.x)
    while True:
        q = policy.q_values(obs) if hasattr(policy, "q_values") else None
        if epsilon and rng.random() < epsilon:
            action = int(rng.integers(3))
        elif q is None:
            action = int(policy.select_action(env.simulation.get_observation(learner)))
        else:
            action = int(q.argmax())
        obs, reward, done, cut, info = env.step(action)
        actions[action] += 1
        rewards.append(reward)
        if q is not None:
            predictions.append(float(q[action]))
        breakdown.update(info["reward_breakdown"])
        hits += info["obstacles_hit"]
        apples += info["apples_collected"]
        arrived |= any(e.entity_id == learner for tick in env.parallel_env.last_events for e in tick.gate_arrivals)
        state = env.simulation.state
        if state.ghost:
            distance += state.ghost.position.distance_to(state.runners[0].position)
        if done or cut:
            break
    env.close()
    if cut:
        raise ValueError("Calibration requires a complete trajectory.")
    empirical = returns_to_go(rewards, gamma)
    error = np.subtract(predictions, empirical) if predictions else None
    return dict(seed=seed, reason=info["termination_reason"], decisions=len(rewards),
                seconds=info["elapsed_seconds"] - reset["tick"] / config.game.simulation_hz,
                return_sum=sum(rewards), discounted_return=empirical[0], components=dict(breakdown),
                rewards=distribution(rewards), actions=actions, apples=apples, hits=hits,
                mean_distance=distance / len(rewards) if chase else None, arrived=arrived,
                predictions=distribution(predictions) if predictions else None, empirical=distribution(empirical),
                bias=float(error.mean()) if predictions else None, rmse=float(np.sqrt(np.square(error).mean())) if predictions else None,
                initial_q=predictions[0] if predictions else None)


def assess(exp, path, role, scenarios, seeds, epsilon):
    data = "scripted" if str(path) == "scripted" else snapshot(path, role)
    cfg = exp.config
    policy = controller(data, role, cfg, 0)
    report = {}
    for name in scenarios:
        rows = [trajectory(cfg, policy, role, seed, name, getattr(exp, role).gamma, epsilon) for seed in seeds]
        seconds = sum(r["seconds"] for r in rows)
        report[name] = dict(rows=rows, seconds_mean=seconds / len(rows), seconds_median=median(r["seconds"] for r in rows),
            outcomes=dict(Counter(r["reason"] for r in rows)), apples_min=60*sum(r["apples"] for r in rows)/seconds,
            penalties_min=60*sum(r["hits"] for r in rows)/seconds, mean_episode_bias=mean(r["bias"] for r in rows) if rows[0]["bias"] is not None else None,
            mean_discounted_return=mean(r["discounted_return"] for r in rows),
            mean_return=mean(r["return_sum"] for r in rows))
    return dict(checkpoint=str(path), identity=data["identity"] if isinstance(data, dict) else data, role=role, epsilon=epsilon,
                gamma=getattr(exp, role).gamma, seeds=seeds, resolved=exp.resolved(), scenarios=report)


def replay_audit(path, role, limit=10000):
    from src.agents.dqn import FrozenPolicy
    from src.environment.observations import ESCAPE_OFFSET
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    data = checkpoint.get("agent", checkpoint)
    if not data or "replay" not in data or data["observation_version"] not in (5, 6):
        raise ValueError("Replay audit requires a full V5 or V6 learner checkpoint.")
    policy = FrozenPolicy.from_state(data, role=role, observation_size=data["observation_size"],
                                     observation_version=data["observation_version"])
    arrays = data["replay"]["arrays"]
    gate = arrays["observations"][:, ESCAPE_OFFSET + 3].bool()
    result = {}
    for name, mask in (("door_present", gate), ("field", ~gate)):
        indices = torch.where(mask)[0].numpy()
        if not len(indices):
            result[name] = {"count": 0}
            continue
        sample = np.random.default_rng(42).choice(indices, min(limit,len(indices)), replace=False)
        q = policy.q_values(arrays["observations"][sample])
        result[name] = dict(count=len(indices), sampled=len(sample), reward=distribution(arrays["rewards"][mask]),
                            terminal_fraction=arrays["terminated"][mask].float().mean().item(),
                            actions=arrays["actions"][mask].bincount(minlength=3).tolist(),
                            executed_q=distribution(q[np.arange(len(sample)), arrays["actions"][sample].numpy()]),
                            greedy_q=distribution(q.max(axis=1)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/club-fair.toml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--replay", action="store_true", help="Audit native replay rewards, actions and Q by door presence.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--role", choices=("runner", "ghost"), default="runner")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--duration", type=int)
    p.add_argument("--epsilon", type=float, default=0.)
    p.add_argument("--scenarios", nargs="+", choices=("weak","moderate","full","gate","gate-varied","gate-chase","navigation","apples"),
                   default=["weak","moderate","full","gate","gate-chase"])
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or not 0 <= args.epsilon <= 1:
        p.error("Choose a fresh output file and epsilon in [0,1].")
    exp = load(args.config, [("environment.match_duration_seconds", args.duration)] if args.duration else [])
    torch.set_num_threads(1)
    seeds = evaluation_seeds(exp.training.seed if args.seed is None else args.seed, args.episodes, args.split)
    result = assess(exp, args.checkpoint, args.role, args.scenarios, seeds, args.epsilon)
    if args.replay:
        result["replay"] = replay_audit(args.checkpoint, args.role)
    json_file(args.output, result)


if __name__ == "__main__":
    main()
