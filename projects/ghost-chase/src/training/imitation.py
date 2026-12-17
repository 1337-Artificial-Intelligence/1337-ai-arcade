"""Fit a supervised policy on seed-disjoint demonstrations and export an RL warm start."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from src.agents.dqn import DQNAgent, atomic_save
from src.environment import GhostChaseEnvironment
from src.environment import observations as schema
from .experiment import load
from .fair_trainer import json_file
from .policies import controller, snapshot
from .runner_env import SEED_SPAN


def collect(exp, role, steps, seed, split, recovery_probability, behavior=None, runner_opponent=None):
    """One seed per map, bounded segments, perturbed executed actions with clean expert labels."""
    offset = {"train": 0, "validation": SEED_SPAN}[split]
    rng = np.random.default_rng(seed + offset)
    x = np.empty((steps, schema.OBSERVATION_SIZE), dtype=np.float32)
    y = np.empty(steps, dtype=np.int64)
    count = episode = disagreements = 0
    while count < steps:
        world = offset + (seed + episode) % SEED_SPAN
        variant = episode % 6
        config = exp.config
        duration = exp.training.durations[(episode // 6) % len(exp.training.durations)]
        config = replace(config, game=replace(config.game, match_duration_seconds=duration))
        chase = role == "ghost" or variant >= 2
        if variant == 0 and role == "runner":
            config = replace(config, world=replace(config.world, apple_probability=0))
        env = GhostChaseEnvironment(config, runner_count=1 + (variant == 5), include_ghost=chase)
        state = env.reset(seed=world, gate_practice=config.escape.enabled and variant == 2)
        learner = role + "_0"
        policies = {key: controller("scripted", key.split("_")[0], config, world + i)
                    for i, key in enumerate(env.active_entity_ids)}
        # Diverse pursuit and runner trajectories also expose learners to recovery states.
        if role == "ghost":
            policies["runner_0"] = controller(runner_opponent or ("obstacle", "pattern", "scripted", "random",
                                               "scripted", "scripted")[variant], "runner", config, world)
        elif chase and variant == 3:
            policies["ghost_0"] = controller("scripted", "ghost", config, world, strength=0.35)
        student = controller(behavior, role, config, world) if behavior is not None else None
        for _ in range(min(1024 if student else 512, steps - count)):
            views = {k: env.get_observation(k) for k in env.active_entity_ids}
            if learner not in views:
                break
            actions = {k: p.select_action(views[k]) for k, p in policies.items() if k in views}
            obs = views[learner]
            x[count] = schema.encode_observation(obs, config)
            y[count] = int(actions[learner])
            if role == "runner":
                visible = replace(obs, obstacles=tuple(schema.upcoming_obstacles(obs, config)[:schema.MAX_OBSTACLES]),
                                  apples=tuple(schema.nearby_apples(obs, config)[:schema.MAX_APPLES]))
                disagreements += policies[learner].select_action(visible) != actions[learner]
            if student and episode % 4 != 0 and rng.random() < 0.9:
                actions[learner] = int(student.q_values(x[count]).argmax())
            if rng.random() < recovery_probability:
                actions[learner] = int(rng.integers(3))
            count += 1
            for _ in range(config.game.ticks_per_decision - state.tick % config.game.ticks_per_decision):
                state, events = env.step(actions)
                for entry in events.escapes:
                    actions.pop(entry.entity_id, None)
                if state.is_finished:
                    break
            if state.is_finished:
                break
        episode += 1
    return torch.from_numpy(x), torch.from_numpy(y), dict(first_world=offset + seed, episodes=episode,
        decisions=count, omitted_geometry_action_changes=disagreements if role == "runner" else None)


def fit(exp, role, root, steps, validation_steps, epochs, recovery, inputs=None, behavior_path=None, runner_opponent=None):
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    behavior = snapshot(behavior_path, role) if behavior_path else None
    x, y, train = collect(exp, role, steps, exp.training.seed, "train", recovery, behavior, runner_opponent)
    vx, vy, validation = collect(exp, role, validation_steps, exp.training.seed, "validation", recovery, behavior, runner_opponent)
    if inputs is not None:
        x[:, inputs:] = 0
        vx[:, inputs:] = 0
    settings = getattr(exp, role)
    agent = DQNAgent(role=role, config=exp.config, settings=settings, device=exp.training.device,
                     seed=exp.training.seed)
    if behavior:
        agent.restore(behavior, resume=False)
    model = agent.online
    if inputs is not None:
        # Zero columns also at inference, so withheld features cannot affect rollouts.
        with torch.no_grad():
            model.network[0].weight[:, inputs:].zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(exp.training.seed)
    collected = perf_counter() - start
    x, y, vx, vy = (v.to(agent.device) for v in (x, y, vx, vy))
    history = []
    best = -1
    for epoch in range(epochs):
        for idx in torch.randperm(steps, generator=generator).split(256):
            loss = F.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = model(vx)
            score = (logits.argmax(1) == vy).float().mean().item()
            history.append(dict(epoch=epoch + 1, agreement=score, loss=F.cross_entropy(logits, vy).item()))
            if score > best:
                best = score
                payload = agent.checkpoint_state(include_replay=False)
                # Positive rescaling keeps the greedy policy and starts RL near zero.
                scale = 1 / max(1.0, logits.abs().max().item())
                head = f"network.{len(model.network) - 1}."
                payload["online"] = {k: v.cpu() * scale if k.startswith(head) else v.cpu()
                                     for k, v in payload["online"].items()}
                payload["provenance"] = dict(method="behavior cloning", epoch=epoch + 1,
                    train=train, validation=validation, behavior_source=str(behavior_path) if behavior else None, seed=exp.training.seed, recovery=recovery,
                    agreement=score, runner_opponent=runner_opponent, head_scale=scale, input_features=inputs or x.shape[1])
                atomic_save(payload, root / f"{role}.pt")
    json_file(root / "imitation.json", dict(train=train, validation=validation, history=history,
        resolved=exp.resolved(), decisions_s=(steps + validation_steps) / collected,
        wall_seconds=perf_counter() - start, autonomous_rollouts="evaluate separately"))
    print(role, root, "validation agreement", best, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/club-fair.toml")
    p.add_argument("--role", choices=("runner", "ghost"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--validation-steps", type=int, default=5000)
    p.add_argument("--runner-opponent", choices=("scripted","obstacle"), help="Focus ghost demonstrations on this opponent.")
    p.add_argument("--behavior-checkpoint", help="Collect corrective labels on states visited by this frozen policy.")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--recovery", type=float, default=0.15)
    p.add_argument("--input-features", type=int, choices=(102, schema.OBSERVATION_SIZE))
    args = p.parse_args()
    if min(args.steps, args.validation_steps, args.epochs) < 1 or not 0 <= args.recovery <= 1:
        p.error("Budgets must be positive and recovery probability must be in [0,1].")
    exp = load(args.config)
    torch.set_num_threads(exp.training.threads)
    fit(exp, args.role, args.output_dir, args.steps, args.validation_steps, args.epochs,
        args.recovery, args.input_features, args.behavior_checkpoint, args.runner_opponent)


if __name__ == "__main__":
    main()
