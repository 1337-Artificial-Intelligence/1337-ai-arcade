"""Runner stage definitions, validation gates and episode-boundary progression."""

from dataclasses import dataclass, field, replace
from math import isfinite
from statistics import mean

from .runner_env import DIFFICULTIES, runner_config


@dataclass(frozen=True)
class Stage:
    name: str
    gates: dict
    env_overrides: dict = field(default_factory=dict)
    min_steps: int = 20_000
    max_steps: int = 400_000
    min_episodes: int = 30
    eval_interval: int = 10_000
    eval_episodes: int = 24
    consecutive: int = 2
    reset_replay: bool = True
    restart_epsilon: float | None = 0.35

    def __post_init__(self):
        if self.name not in DIFFICULTIES or set(self.gates) != set(DIFFICULTIES[self.name]):
            raise ValueError("Gates must cover every difficulty in the stage.")
        if not isinstance(self.env_overrides, dict):
            raise ValueError("Stage env_overrides must be an object.")
        if self.env_overrides:
            for difficulty in DIFFICULTIES[self.name]:
                for variant in range(2 if self.name == "R5" else 1):
                    runner_config(self.name, difficulty, variant, self.env_overrides)
        for n in (
            self.min_steps,
            self.max_steps,
            self.min_episodes,
            self.eval_interval,
            self.eval_episodes,
            self.consecutive,
        ):
            if type(n) is not int or n < 1:
                raise ValueError("Stage counts must be positive integers.")
        if self.min_steps > self.max_steps or self.eval_episodes > 2**30:
            raise ValueError("Invalid stage budget.")
        if type(self.reset_replay) is not bool or (
            self.restart_epsilon is not None and not 0 <= self.restart_epsilon <= 1
        ):
            raise ValueError("Invalid replay or exploration policy.")
        for gates in self.gates.values():
            allowed = {
                "penalties_min",
                "navigation",
                "collision_free",
                "mean_longest_streak",
                "apples_min",
                "survival",
            }
            if not gates or set(gates) - allowed:
                raise ValueError("Unknown or empty advancement criteria.")
            if self.name == "R3" and not {"apples_min", "penalties_min"} <= gates.keys():
                raise ValueError("Apple collection requires an obstacle safety gate.")
            if self.name in ("R4", "R5") and "survival" not in gates:
                raise ValueError("Pursuit stages require a survival gate on every difficulty.")
            if self.name in ("R1", "R2", "R3") and "survival" in gates:
                raise ValueError("Survival is undefined in solo play.")
            for key, value in gates.items():
                if (
                    not isfinite(value)
                    or value < 0
                    or (key in ("survival", "collision_free", "navigation") and value > 1)
                ):
                    raise ValueError(f"Invalid threshold for {key}.")

    def passed(self, report):
        return all(
            report[d][k] is not None
            and (report[d][k] <= limit if k == "penalties_min" else report[d][k] >= limit)
            for d, gates in self.gates.items()
            for k, limit in gates.items()
        )

    def score(self, report):
        rows = list(report.values())
        hits = mean(r["penalties_min"] for r in rows)
        apples = mean(r["apples_min"] for r in rows)
        if self.name in ("R4", "R5"):
            survival = [r["survival"] for r in rows]
            return min(survival), mean(survival), -hits, apples
        row = rows[0]
        if self.name == "R3":
            safe = hits <= self.gates["normal"]["penalties_min"]
            return (safe, apples, -hits) if safe else (False, -hits, apples)
        return -hits, row["navigation"], row["collision_free"]


def stages(overrides=None):
    definitions = [
        Stage("R1", {"easy": dict(penalties_min=7.5, collision_free=0.20, navigation=0.75)}),
        Stage("R2", {"normal": dict(penalties_min=10.0, mean_longest_streak=4.0, navigation=0.75)}),
        Stage("R3", {"normal": dict(penalties_min=10.0, apples_min=12.0)}),
        Stage(
            "R4",
            {
                d: dict(survival=s, penalties_min=10.0)
                for d, s in [("easy", 0.75), ("normal", 0.40)]
            },
        ),
        Stage(
            "R5",
            {
                d: dict(survival=s, penalties_min=10.0, apples_min=6.0)
                for d, s in [("easy", 0.75), ("normal", 0.50), ("hard", 0.125)]
            },
            max_steps=800_000,
        ),
    ]
    overrides = overrides or {}
    if set(overrides) - DIFFICULTIES.keys():
        raise ValueError("Unknown curriculum stage.")
    if any("name" in values for values in overrides.values()):
        raise ValueError("A stage override cannot rename its stage.")
    return {s.name: replace(s, **overrides.get(s.name, {})) for s in definitions}


@dataclass
class Progress:
    stage: str = "R1"
    steps: int = 0
    episodes: int = 0
    successes: int = 0
    last_eval: int = -1
    status: str = "training"

    def training_layout(self, rng, spec):
        if self.stage == "R4":
            probability = 0.5 * min(1.0, self.steps / spec.min_steps)
            return ("normal" if rng.random() < probability else "easy"), 0
        if self.stage == "R5":
            return rng.choice(DIFFICULTIES[self.stage]), rng.randrange(2)
        return DIFFICULTIES[self.stage][0], 0

    def assess(self, spec, results):
        if self.last_eval == self.steps:
            return
        self.last_eval = self.steps
        eligible = self.steps >= spec.min_steps and self.episodes >= spec.min_episodes
        self.successes = self.successes + 1 if eligible and spec.passed(results) else 0
        if self.successes >= spec.consecutive:
            self.status = "mastered"
        elif self.steps >= spec.max_steps:
            self.status = "exhausted"

    def next_stage(self, agent, definitions):
        names = list(DIFFICULTIES)
        if self.status != "mastered" or self.stage == names[-1]:
            raise ValueError("Advancement requires a mastered non-final stage.")
        following = Progress(names[names.index(self.stage) + 1])
        spec = definitions[following.stage]
        if spec.reset_replay:
            agent.replay.clear()
        agent.sync_target()
        if spec.restart_epsilon is not None:
            agent.restart_exploration(max(agent.epsilon, spec.restart_epsilon))
        return following
