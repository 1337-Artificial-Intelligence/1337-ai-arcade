"""One learner per rollout, frozen opponent pools and atomic episode-boundary recovery."""

from __future__ import annotations

from collections import Counter
import copy
import json
import random
import resource
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.environment.observations import OBSERVATION_VERSION

import torch
import numpy as np

from src.agents import DQNAgent
from src.agents.dqn import atomic_save
from src.environment.multi_agent_wrapper import GhostChaseSingleAgentEnv
from .experiment import resolve
from .match_evaluation import duration_panel, panel, rank
from .metrics import MetricLog
from .policies import controller, digest, lightweight
from .runner_env import SEED_SPAN, evaluation_seeds, fair_skill_config


@dataclass(frozen=True)
class Block:
    role: str
    stage: str
    round: int
    steps: int


def blocks(exp, phase):
    t = exp.training
    if phase == "runner":
        if t.runner_steps < len(t.runner_stages):
            raise ValueError("Runner budget must cover every stage.")
        return [Block("runner", stage, 1, t.runner_steps // len(t.runner_stages) + (i < t.runner_steps % len(t.runner_stages)))
                for i, stage in enumerate(t.runner_stages)]
    if phase == "ghost":
        stages = t.ghost_stages if t.ghost_curriculum else ("mixed",)
        if t.ghost_steps < len(stages):
            raise ValueError("Ghost budget must cover every curriculum stage.")
        return [
            Block(
                "ghost",
                s,
                1,
                t.ghost_steps // len(stages) + (i < t.ghost_steps % len(stages)),
            )
            for i, s in enumerate(stages)
        ]
    return [
        Block(role, phase, r + 1, getattr(t, f"{phase}_{role}_steps"))
        for r in range(getattr(t, f"{phase}_rounds"))
        for role in ("runner", "ghost")
    ]


def choose_opponent(role, state, settings, rng):
    chance = rng.random()
    current = state["champions"].get(role)
    history = [
        p
        for p in state["pools"][role]
        if not current or p["identity"] != current["identity"]
    ]
    if chance < settings.scripted_probability:
        return "scripted"
    if (
        chance < settings.scripted_probability + settings.historical_probability
        and history
    ):
        return rng.choice(history)
    return current or (rng.choice(history) if history else "scripted")


GHOST_GROUPS = {
    "G1": ("stay", "up", "down"),
    "G2": ("random", "pattern"),
    "G3": ("obstacle", "scripted"),
}


def stage_opponents(stage, state):
    if stage in GHOST_GROUPS:
        return GHOST_GROUPS[stage]
    policies = list(state["pools"]["runner"])
    best = state["champions"].get("runner")
    if best and all(p["identity"] != best["identity"] for p in policies):
        policies.append(best)
    if not policies:
        raise ValueError(
            "G4 requires a frozen runner. Provide --runner-weights or training.runner_opponents."
        )
    return policies


def opponents(exp, phase, block, state, rng, learner):
    t = exp.training
    if phase == "runner":
        if block.stage in ("R1","R2","R3"):
            return {}
        if block.stage in ("R5","R6") and state["pools"]["ghost"] and rng.random() < .25:
            return {"ghost_0": rng.choice(state["pools"]["ghost"])}
        return {"ghost_0": "scripted"}
    if phase == "ghost":
        stage = rng.choice(t.ghost_stages) if block.stage == "mixed" else block.stage
        return {"runner_0": rng.choice(stage_opponents(stage, state))}
    ids = ["runner_0", "ghost_0"]
    if phase == "competitive":
        ids.append("runner_1")
    return {
        key: choose_opponent(key.split("_")[0], state, t, rng)
        for key in ids
        if key != learner
    }


def skill_score(t, stage, m):
    safe = t.skill_max_penalties / max(.01, m["penalties_min"])
    apples = m["apples_min"] / t.skill_min_apples
    if stage == "R1":
        return safe
    if stage == "R2":
        return min(safe, apples)
    if stage == "R3":
        return m["escape_rate"] / t.skill_gate_rate
    if stage == "R4":
        return (m["escape_rate"] + m["timeout_rate"]) / t.weak_escape_rate
    if stage == "R5":
        return m["normalized_survival"] / t.moderate_survival
    return min(safe, apples, m["survival_seconds_median"] / t.full_survival_seconds)


def runner_skills(exp, candidate, stages, seeds):
    panels, scores = [], []
    for stage in stages:
        if stage == "R3" and not exp.config.escape.enabled:
            continue
        config = fair_skill_config(exp.config, stage)
        durations = (min(60, config.game.match_duration_seconds),)
        if stage == "R6":
            durations = exp.training.durations if exp.training.sample_durations else (config.game.match_duration_seconds,)
        for d in durations:
            cfg = replace(config, game=replace(config.game, match_duration_seconds=d))
            m = panel(cfg, [candidate], None if stage in ("R1","R2","R3") else "scripted", seeds,
                      practice=stage=="R3", varied_gate=stage=="R3", strength={"R4":.25,"R5":.5}.get(stage,1.))
            m["skill"] = stage
            panels.append(m)
            scores.append(skill_score(exp.training, stage, m))
    return [min(scores), scores[-1], panels[-1]["escape_rate"], panels[-1]["normalized_survival"]], panels


def validate(exp, phase, block, candidate, state):
    seeds = evaluation_seeds(
        exp.training.seed, exp.training.evaluation_episodes, "validation"
    )
    champs = state["champions"]
    if phase == "runner" and block.stage != "hard":
        stages = exp.training.runner_stages
        return runner_skills(exp, candidate, stages[:stages.index(block.stage)+1], seeds)
    if phase == "ghost":
        stages = exp.training.ghost_stages if block.stage == "mixed" else (block.stage,)
        rivals = [p for stage in stages for p in stage_opponents(stage, state)]
        # The same maps and opponents evaluate the incumbent and every challenger.
        panels = [duration_panel(exp, [rival], candidate, seeds) for rival in rivals]
    else:
        runner = candidate if block.role == "runner" else champs["runner"]
        ghost = candidate if block.role == "ghost" else champs.get("ghost", "scripted")
        if phase == "runner":
            ghost = "scripted"
        runners = [runner, champs["runner"]] if phase == "competitive" else [runner]
        panels = [duration_panel(exp, runners, ghost, seeds)]
    if phase in ("competitive", "adversarial") and block.role == "runner" and exp.training.assess_mastery:
        skill, retained = runner_skills(exp, candidate, ("R1","R2","R3","R4","R5","R6"), seeds)
        eligible = skill[0] >= 1
        if phase == "competitive":
            reference = duration_panel(exp, [candidate, "scripted"], "scripted", seeds)
            panels.append(reference)
            eligible &= reference["win_rate"] >= exp.training.runner_win_threshold
        return [float(eligible), *rank("runner", panels[-1]), panels[0]["win_rate"], skill[0]], panels + retained
    if block.role == "ghost":
        if phase != "ghost" or block.stage in ("G4","mixed"):
            panels.append(duration_panel(exp, ["scripted"], candidate, seeds))
        scores = [rank("ghost", p) for p in panels]
        weakest = min(m["capture_rate"] for p in panels for m in p["by_duration"].values())
        if exp.training.ghost_field_capture_threshold:
            field = min(m["field_capture_rate"] for p in panels for m in p["by_duration"].values())
            weakest = min(weakest, field * exp.training.ghost_capture_threshold / exp.training.ghost_field_capture_threshold)
        return [weakest, *np.mean(scores, axis=0).tolist()[1:]], panels
    scores = list(zip(*(rank(block.role, p) for p in panels)))
    return [sum(values) / len(values) for values in scores], panels


def context(exp, phase, block, state):
    """Only identical observation, reward and sampling distributions can share replay."""
    settings = exp.resolved()
    roles = {
        "runner": ("ghost",) if block.stage in ("R5", "R6") else (),
        "ghost": ("runner",) if block.stage in ("mixed", "G4") else (),
        "adversarial": ("ghost",) if block.role == "runner" else ("runner",),
        "competitive": ("runner", "ghost") if block.role == "runner" else ("runner",),
    }[phase]
    refs = {k: [p["identity"] for p in state["pools"][k]] for k in roles}
    return {
        **{k: settings[k] for k in ("environment", "physics", "world", "rewards", "escape")},
        "phase": phase,
        "stage": block.stage,
        "pools": refs,
        "active": {
            k: p["identity"] for k, p in state["champions"].items() if k in roles
        },
        "mixture": (
            exp.training.scripted_probability,
            exp.training.historical_probability,
            exp.training.pursuit_strengths,
            exp.training.ghost_stages, exp.training.gate_practice_probability, exp.training.sample_durations, exp.training.durations, exp.training.duration_weights,
        ),
    }


def initialize_agent(exp, block, seed, policy, carry, distribution):
    agent = DQNAgent(
        role=block.role,
        config=exp.config,
        settings=getattr(exp, block.role),
        seed=seed,
        device=exp.training.device,
    )
    if policy is None:
        return agent
    agent.restore(policy, resume=False)
    if exp.training.optimizer == "restore":
        if not carry or "optimizer" not in carry:
            raise ValueError(
                "Optimizer restoration requires matching full training state for the selected weights."
            )
        agent.optimizer.load_state_dict(copy.deepcopy(carry["optimizer"]))
        for group in agent.optimizer.param_groups:
            group["lr"] = agent.settings.learning_rate
    compatible = carry and carry.get("distribution") == distribution
    if distribution["phase"] == "adversarial" and carry and carry.get("distribution"):
        # Explicit off-policy retention across historical one-on-one opponents.
        stable_keys = ("phase", "environment", "physics", "world", "rewards", "escape", "mixture")
        compatible = all(
            carry["distribution"].get(k) == distribution[k] for k in stable_keys
        )
    if (
        exp.training.replay == "retain"
        and compatible
        and carry.get("replay") is not None
    ):
        agent.replay.load_state_dict(carry["replay"])
        agent.decisions = len(agent.replay)
    start = agent.settings.epsilon_start
    if not exp.training.restart_exploration and carry:
        start = max(agent.settings.epsilon_min, carry.get("epsilon", start))
    agent.restart_exploration(start)
    if not exp.training.restart_exploration and carry and "exploration_start" in carry:
        elapsed = carry["exploration_elapsed"]
        agent.decisions = max(agent.decisions, elapsed)
        agent.exploration_origin = agent.decisions - elapsed
        agent.exploration_start = max(
            agent.settings.epsilon_min, carry["exploration_start"]
        )
    return agent


def copy_policy(agent, exp, phase, block, steps, parent, distribution):
    data = lightweight(agent.checkpoint_state(include_replay=False))
    data["online"] = {k: v.detach().cpu().clone() for k, v in data["online"].items()}
    data["identity"] = digest(data)
    data["source"] = f"{phase}/{block.stage}/round-{block.round}/{block.role}@{steps}"
    data["provenance"] = dict(
        source=data["source"],
        parent=parent and parent["identity"],
        parent_source=parent and parent["source"],
        seed=exp.training.seed,
        updates=agent.updates,
        pool=distribution["pools"],
        opponents=distribution["active"],
    )
    return data


def carry_state(agent, settings, distribution):
    carry = dict(
        epsilon=agent.epsilon,
        distribution=distribution,
        exploration_start=agent.exploration_start,
        exploration_elapsed=agent.decisions - agent.exploration_origin,
    )
    if settings.optimizer == "restore":
        carry["optimizer"] = copy.deepcopy(agent.optimizer.state_dict())
    if settings.replay == "retain":
        carry["replay"] = agent.replay.state_dict()
    return carry


def add_history(pool, candidate, limit):
    return ([p for p in pool if p["identity"] != candidate["identity"]] + [candidate])[
        -limit:
    ]


def json_file(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "record"
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)


def recent_metrics(samples, clip):
    losses, norms = np.asarray(samples).T
    return dict(window=len(losses), loss_mean=float(losses.mean()), loss_median=float(np.median(losses)),
                loss_p95=float(np.quantile(losses,.95)), loss_p99=float(np.quantile(losses,.99)),
                gradient_mean=float(norms.mean()), gradient_max=float(norms.max()),
                gradient_p95=float(np.quantile(norms,.95)),
                gradient_after_clip_mean=float(np.minimum(norms, clip).mean()),
                clipped_fraction=float((norms>clip).mean()))


class PhaseTrainer:
    def __init__(
        self, exp, phase, directory, champions, pools, *, carry=None, resume=None
    ):
        self.exp, self.phase, self.root = exp, phase, Path(directory)
        self.plan = blocks(exp, phase)
        self.stop = False
        self.agent = None
        self.clock = perf_counter()
        if resume:
            self.s = torch.load(resume, map_location="cpu", weights_only=True)
            if (
                self.s.get("pipeline_version") != 1
                or self.s.get("observation_version") != OBSERVATION_VERSION
                or self.s["phase"] != phase
                or resolve(self.s["resolved"]).resolved() != exp.resolved()
            ):
                raise ValueError(
                    "Exact resume requires the original phase and resolved experiment."
                )
        else:
            self.s = dict(
                pipeline_version=1, observation_version=OBSERVATION_VERSION,
                resolved=exp.resolved(),
                phase=phase,
                champions=champions,
                pools=pools,
                carry=carry or {},
                index=0,
                active=None,
                agent=None,
                reports=[],
                status="running",
                total_steps=0,
                total_episodes=0,
            )
        self.log = MetricLog(self.root / "metrics", exp.training.tensorboard)
        json_file(self.root / "resolved.json", exp.resolved())

    def request_stop(self, *_):
        self.stop = True

    def save(self):
        now = perf_counter()
        self.s["wall_seconds"] = self.s.get("wall_seconds", 0.0) + now - self.clock
        self.clock = now
        self.s["agent"] = self.agent.checkpoint_state() if self.agent else None
        atomic_save(self.s, self.root / "latest.pt")

    def export(self):
        roles = {b.role for b in self.plan[: self.s["index"]]}
        if self.s["status"] == "complete":
            roles.update(b.role for b in self.plan if b.role in self.s["champions"])
        for role in roles:
            atomic_save(
                {**self.s["champions"][role], "experiment": self.exp.resolved()},
                self.root / role / "best.pt",
            )
        json_file(
            self.root / "summary.json",
            {
                k: self.s[k]
                for k in (
                    "phase",
                    "status",
                    "total_steps",
                    "total_episodes",
                    "wall_seconds",
                    "reports",
                )
                if k in self.s
            },
        )

    def begin(self, block):
        s, t = self.s, self.exp.training
        parent = s["champions"].get(block.role)
        distribution = context(self.exp, self.phase, block, s)
        seed = (
            t.seed
            + s["index"]
            + {"runner": 0, "ghost": 1000, "adversarial": 2000, "competitive": 3000}[
                self.phase
            ]
        ) % SEED_SPAN
        if s["active"] is not None:
            self.agent = DQNAgent(
                role=block.role,
                config=self.exp.config,
                settings=getattr(self.exp, block.role),
                seed=seed,
                device=t.device,
            )
            self.agent.restore(s["agent"])
            return
        self.agent = initialize_agent(
            self.exp, block, seed, parent, s["carry"].get(block.role), distribution
        )
        score, metrics = (
            validate(self.exp, self.phase, block, parent, s) if parent else (None, [])
        )
        s["active"] = dict(
            steps=0,
            episodes=0,
            best=parent,
            score=score,
            validation=metrics,
            best_carry=s["carry"].get(block.role),
            last_eval=0,
            last_save=0,
            last_log=0,
            distribution=distribution,
            seconds=0.0,
            sums={},
            updates=0,
        )
        self.save()

    def imitate(self, examples, labels, rng):
        """Fit expert vertical actions from learner-visited states, only during runner training."""
        a, agent = self.s["active"], self.agent
        x = torch.from_numpy(np.stack(examples))
        y = torch.tensor(labels, dtype=torch.long)
        if "examples" in a:
            x = torch.cat((a["examples"], x))
            y = torch.cat((a["labels"], y))
        capacity = agent.settings.replay_capacity
        a["examples"], a["labels"] = x[-capacity:].clone(), y[-capacity:].clone()
        size = len(a["labels"])
        batch_size = min(size, agent.settings.batch_size)
        generator = torch.Generator().manual_seed(rng.randrange(SEED_SPAN))
        batches = (len(examples) + batch_size - 1) // batch_size
        for _ in range(self.exp.training.imitation_epochs * batches):
            indices = torch.randint(size, (batch_size,), generator=generator)
            inputs = a["examples"][indices].to(agent.device)
            targets = a["labels"][indices].to(agent.device)
            loss = torch.nn.functional.cross_entropy(agent.online(inputs), targets)
            agent.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                agent.online.parameters(),
                agent.settings.gradient_clip,
                error_if_nonfinite=True,
            )
            agent.optimizer.step()
            a["imitation_updates"] = a.get("imitation_updates", 0) + 1

    def episode(self, block, remaining):
        a, s, t = self.s["active"], self.s, self.exp.training
        rng = random.Random(f"{t.seed}/{self.phase}/{s['index']}/{a['episodes']}")
        seed = rng.randrange(SEED_SPAN)
        slot = (
            rng.randrange(2)
            if self.phase == "competitive" and block.role == "runner"
            else 0
        )
        learner = f"{block.role}_{slot}"
        specs = opponents(self.exp, self.phase, block, s, rng, learner)
        strength = rng.choice(t.pursuit_strengths) if self.phase == "runner" else 1
        config = self.exp.config
        if t.sample_durations:
            # Counter-based stream. Its index (phase/block/episode) is checkpointed.
            duration_rng = random.Random(f"duration/{t.seed}/{self.phase}/{s['index']}/{a['episodes']}")
            seconds = duration_rng.choices(t.durations, weights=t.duration_weights)[0]
            config = replace(config, game=replace(config.game, match_duration_seconds=seconds))
        config = fair_skill_config(config, block.stage)
        counts = a.setdefault("duration_counts", {})
        seconds = str(config.game.match_duration_seconds)
        counts[seconds] = counts.get(seconds, 0) + 1
        if block.stage in ("R4","R5","R6"):
            strength = {"R4":.25,"R5":rng.choice((.25,.5,1.)), "R6":1.}[block.stage]
        frozen = {
            key: controller(
                spec,
                key.split("_")[0],
                config,
                rng.randrange(SEED_SPAN),
                strength=strength,
            )
            for key, spec in specs.items()
        }
        env = GhostChaseSingleAgentEnv(
            config,
            learner_id=learner,
            runner_count=1 + (self.phase == "competitive"),
            include_ghost=bool("ghost_0" in frozen or block.role=="ghost"),
            opponents=frozen,
            max_decisions=remaining,
        )
        teacher = (
            controller("scripted", "runner", config, seed)
            if self.phase == "runner" and t.imitation_epochs
            else None
        )
        examples, labels = [], []
        report_episode = (a["episodes"] + 1) % t.episode_log_interval == 0
        actions = [0, 0, 0]
        rewards = Counter()
        hits = apples = random_actions = overrides = 0
        discount, discounted, separation = 1., 0., 0.
        arrived = False
        self.agent.diagnostic_interval = t.diagnostic_interval
        if t.bound_runner_targets and block.role == "runner":
            from src.environment.rewards import runner_return_ceiling
            self.agent.return_ceiling = runner_return_ceiling(config, self.agent.settings.gamma)
        start = perf_counter()
        try:
            practice = (config.escape.enabled and self.phase in ("runner", "ghost")
                        and random.Random(f"gate-practice/{seed}").random() < t.gate_practice_probability)
            if block.stage.startswith("R"):
                practice = block.stage == "R3"
            a["practice_episodes"] = a.get("practice_episodes", 0) + int(practice)
            obs, reset_info = env.reset(seed=seed, options={"world_seed": seed, "gate_practice": practice, "varied_gate": block.stage == "R3"})
            initial = env.simulation.state
            arrived = bool(block.role == "runner" and initial.door and initial.get_runner(learner).x >= initial.door.x)
            while True:
                action = self.agent.select_action(obs)
                overridden = False
                if teacher:
                    label = teacher.select_action(
                        env.simulation.get_observation(learner)
                    )
                    examples.append(obs)
                    labels.append(int(label))
                    if rng.random() < t.teacher_probability:
                        action = label
                        overridden = True
                nxt, reward, done, cut, info = env.step(action)
                if report_episode:
                    actions[action] += 1
                    random_actions += self.agent.last_exploratory and not overridden
                    overrides += overridden
                    rewards.update(info["reward_breakdown"])
                    hits += info["obstacles_hit"]
                    apples += info["apples_collected"]
                    discounted += discount * reward
                    discount *= self.agent.settings.gamma
                    arrived |= any(e.entity_id == learner for tick in env.parallel_env.last_events for e in tick.gate_arrivals)
                    state = env.simulation.state
                    if state.ghost:
                        separation += min(r.position.distance_to(state.ghost.position) for r in (
                            (state.get_runner(learner),) if block.role == "runner" else state.active_runners or state.runners))
                try:
                    update = self.agent.observe(obs, action, reward, nxt, done, cut)
                except RuntimeError as exc:
                    if "non-finite" in str(exc).lower() or "nonfinite" in str(exc).lower():
                        self.log.write("optimization_failure", s["total_steps"] + env.parallel_env.decision_count,
                                       nonfinite=1, seed=seed, learner=learner, error=str(exc))
                    raise
                if update:
                    for key in ("loss", "mean_q", "gradient_norm", "mean_target"):
                        a["sums"][key] = a["sums"].get(key, 0.0) + getattr(update, key)
                    a["updates"] += 1
                    recent = a.setdefault("recent", [])
                    recent.append((update.loss, update.gradient_norm))
                    if len(recent) > t.diagnostic_window:
                        del recent[0]
                    if update.distributions:
                        self.log.write("optimization", s["total_steps"] + env.parallel_env.decision_count,
                                       **update.distributions, **recent_metrics(recent, self.agent.settings.gradient_clip))
                obs = nxt
                if done or cut:
                    break
        finally:
            env.close()
        if examples:
            self.imitate(examples, labels, rng)
        count = env.parallel_env.decision_count
        if report_episode:
            self.log.write("episode", s["total_steps"] + count, seed=seed, learner=learner, stage=block.stage,
                           practice=practice, reason=info["termination_reason"], apples=apples, obstacles=hits,
                           elapsed=info["elapsed_seconds"]-reset_info["tick"]/config.game.simulation_hz,
                           return_sum=rewards["total"], discounted_return=discounted, components=dict(rewards),
                           separation=separation/count if state.ghost else None, arrived=arrived,
                           escaped=info["termination_reason"]=="escaped" and block.role=="runner",
                           actions=dict(zip(("up","stay","down"), actions)), exploratory=random_actions/count,
                           teacher_fraction=overrides/count, epsilon=self.agent.epsilon)
        a["seconds"] += perf_counter() - start
        a["steps"] += count
        a["episodes"] += 1
        s["total_steps"] += count
        s["total_episodes"] += 1

    def consider(self, block):
        a, s = self.s["active"], self.s
        policy = copy_policy(
            self.agent,
            self.exp,
            self.phase,
            block,
            a["steps"],
            s["champions"].get(block.role),
            a["distribution"],
        )
        score, metrics = validate(self.exp, self.phase, block, policy, s)
        if a["score"] is None or score > a["score"]:
            a.update(
                best=policy,
                score=score,
                validation=metrics,
                best_carry=carry_state(
                    self.agent, self.exp.training, a["distribution"]
                ),
            )
        a["last_eval"] = a["steps"]
        self.log.write(
            "validation",
            s["total_steps"],
            score=score[0],
            best=a["score"][0],
            seconds=metrics[0]["seconds_mean"],
            panels=[{k: v for k, v in m.items() if k != "rows"} for m in metrics],
        )

    def finish_block(self, block, mastered):
        a, s, t = self.s["active"], self.s, self.exp.training
        best = a["best"]
        if block.stage.startswith("R"):
            atomic_save(best, self.root / "stages" / block.stage / "best.pt")
        s["champions"][block.role] = best
        s["carry"][block.role] = a["best_carry"]
        s["pools"][block.role] = add_history(s["pools"][block.role], best, t.pool_size)
        s["reports"].append(
            dict(
                role=block.role,
                stage=block.stage,
                round=block.round,
                steps=a["steps"],
                episodes=a["episodes"], practice_episodes=a.get("practice_episodes", 0), duration_counts=a.get("duration_counts", {}),
                updates=a["updates"],
                imitation_updates=a.get("imitation_updates", 0),
                mastered=mastered,
                selected=best["source"],
                identity=best["identity"],
                validation=a["validation"],
                rollout_seconds=a["seconds"],
                process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 1024,
                gpu_peak_tensor_mib=(
                    torch.cuda.max_memory_allocated(self.agent.device) / 2**20
                    if self.agent.device.type == "cuda"
                    else None
                ),
                decisions_s=a["steps"] / a["seconds"],
                stability={k: v / max(1, a["updates"]) for k, v in a["sums"].items()},
            )
        )
        self.log.write(
            "block",
            s["total_steps"],
            updates=a["updates"],
            epsilon=self.agent.epsilon,
            decisions_s=a["steps"] / a["seconds"],
            **s["reports"][-1]["stability"],
        )
        print(
            f"{self.phase} {block.stage} round {block.round} {block.role}: {a['steps']} transitions, "
            f"{a['updates']} updates, {a['steps'] / a['seconds']:.0f} decisions/s, validation {a['score'][0]:.3f}, mastered={mastered}",
            flush=True,
        )
        # Keep the exact final learner state available for subsequent explicit fine-tuning.
        atomic_save(
            {
                "agent": self.agent.checkpoint_state(),
                "experiment": self.exp.resolved(),
                "distribution": a["distribution"],
                "provenance": dict(
                    phase=self.phase,
                    stage=block.stage,
                    round=block.round,
                    steps=a["steps"],
                    updates=a["updates"],
                    seed=t.seed,
                    opponents=a["distribution"]["active"],
                    selection=best["source"],
                ),
            },
            self.root / block.role / "last-training.pt",
        )
        s["active"] = None
        s["index"] += 1
        self.agent = None
        if not mastered and t.progression == "strict":
            s["status"] = "unmastered"
        elif s["total_episodes"] >= t.max_episodes and s["index"] < len(self.plan):
            s["status"] = "unmastered" if t.progression == "strict" else "complete"
        elif s["index"] == len(self.plan):
            s["status"] = "complete"
        self.save()
        self.export()

    def run(self):
        s, t = self.s, self.exp.training
        try:
            while s["index"] < len(self.plan) and s["status"] == "running":
                block = self.plan[s["index"]]
                self.begin(block)
                a = s["active"]
                while True:
                    if self.stop:
                        self.save()
                        return "interrupted"
                    self.episode(block, block.steps - a["steps"])
                    end = (
                        a["steps"] >= block.steps
                        or s["total_episodes"] >= t.max_episodes
                    )
                    if end or a["steps"] - a["last_eval"] >= t.evaluation_interval:
                        self.consider(block)
                        threshold = (
                            t.runner_win_threshold
                            if block.role == "runner"
                            else t.ghost_capture_threshold
                        )
                        if block.stage.startswith("R") or (block.role=="runner" and self.phase in ("competitive","adversarial")):
                            threshold = 1.
                        mastered = (
                            a["score"][0] >= threshold if t.assess_mastery else None
                        )
                        if end or (mastered and t.progression == "strict"):
                            self.finish_block(block, mastered)
                            if self.stop:
                                return "interrupted"
                            break
                    if a["steps"] - a["last_log"] >= t.progress_interval or self.stop:
                        self.log.write(
                            "train",
                            s["total_steps"],
                            epsilon=self.agent.epsilon,
                            decisions_s=a["steps"] / a["seconds"],
                            replay=len(self.agent.replay),
                            **{
                                k: v / max(1, a["updates"])
                                for k, v in a["sums"].items()
                            },
                        )
                        print(
                            f"{self.phase} {block.role} {a['steps']}/{block.steps}",
                            flush=True,
                        )
                        a["last_log"] = a["steps"]
                    if a["steps"] - a["last_save"] >= t.checkpoint_interval:
                        a["last_save"] = a["steps"]
                        self.save()
            self.export()
            return s["status"]
        finally:
            self.log.close()
