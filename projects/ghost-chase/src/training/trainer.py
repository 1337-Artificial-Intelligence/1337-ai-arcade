"""Synchronous DQN rollout and episode-boundary runner curriculum orchestration."""

from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import random
from time import perf_counter
from uuid import uuid4

from src.agents import RunnerAgent
from .curriculum import Progress, Stage
from .evaluation import evaluate
from .metrics import EpisodeMetrics, summarize
from .runner_env import DIFFICULTIES, SEED_SPAN, evaluation_seeds, make_env, runner_config


def environment_contract(definitions):
    configs = [
        asdict(runner_config(stage, d, v, definitions[stage].env_overrides))
        for stage, ds in DIFFICULTIES.items()
        for d in ds
        for v in range(2 if stage == "R5" else 1)
    ]
    # Exclude unrelated display, camera and default trainer preferences.
    relevant = [
        {k: c[k] for k in ("difficulty", "game", "physics", "world", "rewards")} for c in configs
    ]
    for item in relevant:
        item["difficulty"] = item["difficulty"].value
    return relevant


def train_episode(env, agent, seed, metrics):
    obs, info = env.reset(seed=seed, options={"world_seed": seed})
    sums = Counter()
    updates = 0
    while True:
        action = agent.select_action(obs)
        previous = env.simulation.state
        following, reward, terminated, truncated, info = env.step(action)
        update = agent.observe(obs, action, reward, following, terminated, truncated)
        metrics.record(previous, env.simulation.state, env.parallel_env.last_events, action, info)
        if update is not None:
            updates += 1
            for key in ("loss", "mean_q", "mean_target", "gradient_norm"):
                sums[key] += getattr(update, key)
        if terminated or truncated:
            break
        obs = following
    return metrics.finish(env.config.game.simulation_hz, info["termination_reason"]), {
        key: val / updates for key, val in sums.items()
    }


@dataclass(frozen=True)
class RunSettings:
    seed: int = 42
    fixed: bool = False
    checkpoint_interval: int = 100

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer.")
        if type(self.checkpoint_interval) is not int or self.checkpoint_interval < 1:
            raise ValueError("Checkpoint interval must be positive.")


class RunnerTrainer:
    def __init__(self, agent, definitions, settings, checkpoints, log, stage="R1"):
        self.agent = agent
        self.definitions = definitions
        self.settings = settings
        self.checkpoints = checkpoints
        self.log = log
        self.progress = Progress(stage)
        self.run_id = uuid4().hex
        self.maps = random.Random(f"maps/{settings.seed}")
        self.layouts = random.Random(f"layouts/{settings.seed}")
        self.environment = environment_contract(definitions)
        self.episodes = self.ticks = 0
        self.best = {}
        self.execution = {}
        self.mastered = []
        self.runtime = self.rollout_time = 0.0
        self.recent = deque(maxlen=20)
        self.stop_requested = False

    def request_stop(self, *args):
        self.stop_requested = True

    @property
    def spec(self):
        return self.definitions[self.progress.stage]

    def state(self):
        return dict(
            trainer_version=1,
            run_id=self.run_id,
            execution=self.execution,
            settings=asdict(self.settings),
            definitions={k: asdict(v) for k, v in self.definitions.items()},
            environment=self.environment,
            progress=asdict(self.progress),
            mastered=self.mastered,
            episodes=self.episodes,
            ticks=self.ticks,
            transitions=self.agent.decisions,
            seed_split=dict(base=self.settings.seed, span=SEED_SPAN),
            best=self.best,
            maps=self.maps.getstate(),
            layouts=self.layouts.getstate(),
            recent=list(self.recent),
            runtime=self.runtime,
            rollout_time=self.rollout_time,
            agent=self.agent.checkpoint_state(),
        )

    @classmethod
    def restore(cls, data, device, checkpoints, log):
        from src.agents import DQNSettings

        settings = RunSettings(**data["settings"])
        definitions = {k: Stage(**v) for k, v in data["definitions"].items()}
        if (
            set(definitions) != set(DIFFICULTIES)
            or any(k != v.name for k, v in definitions.items())
            or data["seed_split"] != dict(base=settings.seed, span=SEED_SPAN)
            or data["environment"] != environment_contract(definitions)
        ):
            raise ValueError("Incompatible curriculum environment or seeds.")
        state = data["agent"]
        agent = RunnerAgent(
            settings=DQNSettings(**state["settings"]), seed=settings.seed, device=device
        )
        result = cls(agent, definitions, settings, checkpoints, log)
        progress = Progress(**data["progress"])
        if (
            progress.stage not in definitions
            or progress.status not in ("training", "exhausted", "mastered")
            or not 0 <= progress.steps <= data["transitions"] == state["decisions"]
            or not 0 <= progress.episodes <= data["episodes"]
            or not -1 <= progress.last_eval <= progress.steps
            or progress.successes < 0
        ):
            raise ValueError("Invalid curriculum counters.")
        agent.restore(state)
        result.execution = data["execution"]
        result.progress = progress
        for key in ("run_id", "episodes", "ticks", "runtime", "rollout_time", "best", "mastered"):
            setattr(result, key, data[key])
        result.maps.setstate(data["maps"])
        result.layouts.setstate(data["layouts"])
        result.recent.extend(data["recent"])
        for stage, best in result.best.items():
            checkpoints.policy(stage, best["policy"])
        return result

    def validate(self):
        start = perf_counter()
        p, agent = self.progress, self.agent
        seeds = evaluation_seeds(self.settings.seed, self.spec.eval_episodes, "validation")
        result = evaluate(p.stage, seeds, agent, self.spec.env_overrides)
        score = self.spec.score(result)
        best = self.best.get(p.stage)
        if best is None or score > best["score"]:
            policy = deepcopy(agent.checkpoint_state(include_replay=False))
            self.best[p.stage] = dict(
                score=score, results=result, step=agent.decisions, policy=policy
            )
            self.checkpoints.policy(p.stage, policy)
        p.assess(self.spec, result)
        if p.status == "mastered" and p.stage not in self.mastered:
            self.mastered.append(p.stage)
        self.log.write(
            "validation",
            agent.decisions,
            stage=p.stage,
            results=result,
            seeds=seeds,
            gates=self.spec.gates,
            successes=p.successes,
            status=p.status,
            best=self.best[p.stage]["score"],
            best_step=self.best[p.stage]["step"],
            duration=perf_counter() - start,
        )
        print(
            f"[{p.stage}] validation at {agent.decisions:,} | score {score} | "
            f"{p.successes}/{self.spec.consecutive} | {p.status}",
            flush=True,
        )

    def run(self, episodes=None, max_steps=None):
        if (episodes is None and max_steps is None) or any(
            type(n) is not int or n < 1 for n in (episodes, max_steps) if n is not None
        ):
            raise ValueError("Supply a positive episode or transition budget.")
        start = perf_counter()
        initial_runtime = self.runtime
        begin_steps, begin_eps, begin_ticks, begin_updates = (
            self.agent.decisions,
            self.episodes,
            self.ticks,
            self.agent.updates,
        )

        def save(archive=False, boundary=None):
            self.runtime = initial_runtime + perf_counter() - start
            before = perf_counter()
            self.checkpoints.save(self.state(), archive=archive, boundary=boundary)
            self.log.write(
                "checkpoint",
                self.agent.decisions,
                duration=perf_counter() - before,
                stage=self.progress.stage,
                boundary=boundary,
            )

        while (
            (episodes is None or self.episodes - begin_eps < episodes)
            and (max_steps is None or self.agent.decisions - begin_steps < max_steps)
            and not self.stop_requested
        ):
            p = self.progress
            if p.status == "exhausted":
                break
            if p.status == "mastered":
                if self.settings.fixed or p.stage == "R5":
                    break
                self.progress = p.next_stage(self.agent, self.definitions)
                self.recent.clear()
                continue
            if p.last_eval < 0:
                self.validate()
                if self.stop_requested:
                    break
            remaining = self.spec.max_steps - p.steps
            if max_steps is not None:
                remaining = min(remaining, max_steps - (self.agent.decisions - begin_steps))
            before = perf_counter()
            difficulty, variant = p.training_layout(self.layouts, self.spec)
            seed = self.maps.randrange(SEED_SPAN)
            env = make_env(
                p.stage, difficulty, variant, remaining, overrides=self.spec.env_overrides
            )
            try:
                row, learning = train_episode(env, self.agent, seed, EpisodeMetrics())
            finally:
                env.close()
            self.rollout_time += perf_counter() - before
            self.recent.append(row)
            self.episodes += 1
            self.ticks += row["ticks"]
            p.steps += row["decisions"]
            p.episodes += 1
            rolling = summarize(self.recent)
            elapsed = perf_counter() - start
            rate = (self.agent.decisions - begin_steps) / elapsed
            self.log.write(
                "episode",
                self.agent.decisions,
                episode=self.episodes,
                stage=p.stage,
                difficulty=difficulty,
                variant=variant,
                map_seed=seed,
                gameplay=row,
                rolling=rolling,
                learning=learning,
                stage_steps=p.steps,
                stage_episodes=p.episodes,
                epsilon=self.agent.epsilon,
                lr=self.agent.optimizer.param_groups[0]["lr"],
                replay=len(self.agent.replay),
                updates=self.agent.updates,
                syncs=self.agent.target_syncs,
                transitions_s=rate,
                ticks_s=(self.ticks - begin_ticks) / elapsed,
                updates_s=(self.agent.updates - begin_updates) / elapsed,
            )
            if self.episodes % 20 == 0:
                print(
                    f"[{p.stage}] ep {self.episodes} | {self.agent.decisions:,} steps | "
                    f"ε {self.agent.epsilon:.3f} | penalties/min {rolling['penalties_min']:.2f} | "
                    f"apples/min {rolling['apples_min']:.2f} | replay {len(self.agent.replay):,} | "
                    f"loss {learning.get('loss', 0.0):.4f} | {rate:.0f} transitions/s",
                    flush=True,
                )
            if p.steps - p.last_eval >= self.spec.eval_interval or p.steps >= self.spec.max_steps:
                self.validate()
            if p.status != "training" or self.episodes % self.settings.checkpoint_interval == 0:
                save(True, p.stage if p.status != "training" else None)

        save()
        self.runtime = initial_runtime + perf_counter() - start
        summary = dict(
            stage=self.progress.stage,
            status=self.progress.status,
            mastered=list(self.mastered),
            episodes=self.episodes,
            steps=self.agent.decisions,
            updates=self.agent.updates,
            epsilon=self.agent.epsilon,
            runtime=self.runtime,
            rollout_seconds=self.rollout_time,
            transitions_s=self.agent.decisions / self.runtime,
            interrupted=self.stop_requested,
        )
        self.log.write("run_end", self.agent.decisions, **summary)
        return summary
