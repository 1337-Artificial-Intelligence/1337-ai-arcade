"""Validated event profiles. TOML and CLI overrides share one schema."""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from src.config import Config, Difficulty, create_config
from src.agents.dqn import DQNSettings


@dataclass(frozen=True)
class Schedule:
    seed: int = 42
    device: str = "cpu"
    threads: int = 4
    runner_steps: int = 200000
    ghost_steps: int = 200000
    adversarial_rounds: int = 2
    adversarial_runner_steps: int = 100000
    adversarial_ghost_steps: int = 100000
    competitive_rounds: int = 2
    competitive_runner_steps: int = 100000
    competitive_ghost_steps: int = 100000
    max_episodes: int = 100000
    evaluation_interval: int = 25000
    evaluation_episodes: int = 4
    checkpoint_interval: int = 25000
    bound_runner_targets: bool = False
    diagnostic_interval: int = 128  # Optimization updates per sampled distribution, zero disables.
    diagnostic_window: int = 256
    episode_log_interval: int = 1
    progress_interval: int = 2500
    progression: str = "budget"
    assess_mastery: bool = True
    runner_win_threshold: float = 0.6
    ghost_capture_threshold: float = 0.6
    ghost_field_capture_threshold: float = 0.0
    pool_size: int = 3
    scripted_probability: float = 0.25
    historical_probability: float = 0.25
    replay: str = "reset"
    optimizer: str = "reset"
    restart_exploration: bool = True
    runner_stages: tuple = ("hard",)
    skill_max_penalties: float = 5.
    skill_min_apples: float = 20.
    skill_gate_rate: float = .95
    weak_escape_rate: float = .4
    moderate_survival: float = .7
    full_survival_seconds: float = 40.
    ghost_curriculum: bool = True
    ghost_stages: tuple = ("G1", "G2", "G3", "G4")
    imitation_epochs: int = 0
    teacher_probability: float = 0.8
    durations: tuple = (60, 120, 180)
    duration_weights: tuple = (0.25, 0.25, 0.50)
    sample_durations: bool = False
    gate_practice_probability: float = 0.0
    pursuit_strengths: tuple = (1.0,)
    runner_opponents: tuple = ()
    ghost_opponents: tuple = ()
    tensorboard: bool = True
    # Validation preference for an event match, in seconds and timeout fraction.
    target_match_seconds: float = 60.0
    target_timeout_rate: float = 0.25

    def __post_init__(self):
        if (not self.durations or len(set(self.durations)) != len(self.durations)
                or any(type(d) is not int or d <= 0 for d in self.durations)
                or len(self.durations) != len(self.duration_weights)
                or any(type(w) not in (float, int) or not math.isfinite(w) or w < 0 for w in self.duration_weights)
                or not math.isclose(sum(self.duration_weights), 1.0)):
            raise ValueError("Duration sampling needs distinct positive durations and probabilities summing to one.")
        if self.device not in ("cpu", "cuda", "auto") or self.progression not in (
            "budget",
            "strict",
        ):
            raise ValueError("Unknown device or progression.")
        if not self.assess_mastery and self.progression == "strict":
            raise ValueError("Strict progression requires mastery assessment.")
        if self.replay not in ("reset", "retain") or self.optimizer not in (
            "reset",
            "restore",
        ):
            raise ValueError("Unknown replay or optimizer policy.")
        if not 0 <= self.seed < 2**30:
            raise ValueError("Use a base seed in [0, 2**30).")
        if self.diagnostic_interval < 0:
            raise ValueError("Diagnostic interval must be nonnegative.")
        if self.imitation_epochs < 0:
            raise ValueError("imitation_epochs must be non-negative.")
        for f in fields(self):
            v = getattr(self, f.name)
            if type(v) is int and f.name not in ("seed", "imitation_epochs", "diagnostic_interval") and v < 1:
                raise ValueError(f"{f.name} must be positive.")
        for key in (
            "scripted_probability",
            "historical_probability",
            "runner_win_threshold",
            "ghost_capture_threshold", "ghost_field_capture_threshold",
            "target_timeout_rate",
            "teacher_probability", "gate_practice_probability",
        ):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be a probability.")
        if self.scripted_probability + self.historical_probability > 1:
            raise ValueError("Opponent probabilities exceed one.")
        if (not self.runner_stages or len(set(self.runner_stages)) != len(self.runner_stages)
                or any(v not in ("hard","R1","R2","R3","R4","R5","R6") for v in self.runner_stages)
                or ("hard" in self.runner_stages and self.runner_stages != ("hard",))):
            raise ValueError("Select distinct runner stages R1–R6 or the legacy hard block.")
        if (min(self.skill_max_penalties, self.skill_min_apples, self.full_survival_seconds) <= 0
                or any(not 0 < x <= 1 for x in (self.skill_gate_rate,self.weak_escape_rate,self.moderate_survival))):
            raise ValueError("Invalid runner skill thresholds.")
        if not self.ghost_stages or any(
            v not in ("G1", "G2", "G3", "G4") for v in self.ghost_stages
        ):
            raise ValueError("Expected nonempty G1–G4 ghost_stages.")
        if not self.pursuit_strengths or any(
            type(v) not in (float, int) or not 0 < v <= 1
            for v in self.pursuit_strengths
        ):
            raise ValueError(
                "pursuit_strengths must contain steering probabilities in (0,1]."
            )
        if any(
            not isinstance(v, str) or not v
            for v in (*self.runner_opponents, *self.ghost_opponents)
        ):
            raise ValueError("Opponent lists require checkpoint paths.")
        if self.target_match_seconds <= 0 or self.evaluation_episodes > 2**30:
            raise ValueError("Invalid validation panel settings.")


@dataclass(frozen=True)
class Controllers:
    runner: str = "learned"
    ghost: str = "learned"

    def __post_init__(self):
        if any(value not in ("learned", "scripted") for value in (self.runner, self.ghost)):
            raise ValueError("Controllers must be learned or scripted.")


@dataclass(frozen=True)
class Experiment:
    config: Config
    runner: DQNSettings
    ghost: DQNSettings
    training: Schedule

    controllers: Controllers = Controllers()

    def resolved(self):
        c = self.config
        return dict(
            controllers=asdict(self.controllers),
            environment=dict(difficulty=c.difficulty.value, **asdict(c.game)),
            escape=asdict(c.escape), effects=asdict(c.effects),
            physics=asdict(c.physics),
            world=asdict(c.world),
            rewards=asdict(c.rewards),
            runner=asdict(self.runner),
            ghost=asdict(self.ghost),
            training=asdict(self.training),
        )


def _update(obj, values):
    if not isinstance(values, dict):
        raise ValueError(f"Expected a table for {type(obj).__name__}.")
    data = {}
    for key, value in values.items():
        if key not in {f.name for f in fields(obj)}:
            raise ValueError(f"Unknown {type(obj).__name__} setting {key}.")
        default = getattr(obj, key)
        if type(default) is float:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key} requires a finite number.")
            value = float(value)
        elif type(default) is tuple and type(value) in (tuple, list):
            value = tuple(value)
        elif type(value) is not type(default):
            # Difficulty presets sometimes use integer literals for world distances.
            f = next(f for f in fields(obj) if f.name == key)
            if str(f.type) == "float" and type(value) is float and math.isfinite(value):
                pass
            else:
                raise ValueError(f"Invalid type for {key}.")
        data[key] = value
    return replace(obj, **data)


def resolve(data=None, overrides=()):
    groups = {
        "controllers", "environment", "escape", "effects",
        "physics",
        "world",
        "rewards",
        "runner",
        "ghost",
        "training",
    }
    data = {} if data is None else data
    if (
        not isinstance(data, dict)
        or set(data) - groups
        or any(not isinstance(v, dict) for v in data.values())
    ):
        raise ValueError("Unknown experiment group or invalid table.")
    tables = {k: dict(data.get(k, {})) for k in groups}
    for key, value in overrides:
        group, dot, name = key.partition(".")
        if group not in groups or not dot:
            raise ValueError(f"Expected group.setting, got {key}.")
        tables[group][name] = value
    tables["escape"].setdefault("enabled", True)
    timing = tables["environment"]
    c = create_config(Difficulty(timing.pop("difficulty", "hard")))
    c = replace(
        c,
        game=_update(c.game, {"match_duration_seconds": 180, **timing}),
        **{
            g: _update(getattr(c, g), tables[g])
            for g in ("physics", "world", "rewards", "escape", "effects")
        },
    )
    agents = {
        k: _update(DQNSettings.from_training_config(c.training), tables[k])
        for k in ("runner", "ghost")
    }
    schedule = _update(Schedule(), tables["training"])
    if "R3" in schedule.runner_stages and not c.escape.enabled:
        raise ValueError("R3 gate practice requires escape mechanics.")
    if schedule.bound_runner_targets and agents["runner"].gamma == 1:
        raise ValueError("Bounded targets require runner.gamma below one.")
    if c.escape.enabled and c.escape.preview_seconds > min((*c.game.available_durations,
            *(schedule.durations if schedule.sample_durations else (c.game.match_duration_seconds,)))):
        raise ValueError("Escape preview exceeds a selectable duration.")
    if c.escape.enabled and c.escape.window_policy == "fixed":
        longest = max((*c.game.available_durations, *(schedule.durations if schedule.sample_durations else ()),
                       c.game.match_duration_seconds))
        replace(c, game=replace(c.game, match_duration_seconds=longest))
    return Experiment(c, **agents, training=schedule, controllers=_update(Controllers(), tables["controllers"]))


def load(path=None, overrides=()):
    if path is None:
        data = {}
    elif Path(path).suffix == ".json":
        data = json.loads(Path(path).read_text())
        data.setdefault("escape", {"enabled": False})
        # Packaged configs contain every resolved field. Changing difficulty at the
        # menu must also switch all inherited physics and generation preset values.
        old = data.get("environment", {}).get("difficulty", "hard")
        requested = dict(overrides).get("environment.difficulty", old)
        if requested != old:
            base = resolve({"environment": {"difficulty": old}}).resolved()
            for group in ("environment", "physics", "world"):
                data[group] = {
                    k: v
                    for k, v in data.get(group, {}).items()
                    if v != base[group].get(k) or k == "match_duration_seconds"
                }
    else:
        with Path(path).open("rb") as stream:
            data = tomllib.load(stream)
    return resolve(data, overrides)


def assignment(raw):
    key, sep, value = raw.partition("=")
    if not key or not sep or not value:
        raise ValueError(f"Expected group.setting=value, got {raw}.")
    try:
        value = tomllib.loads("value=" + value)["value"]
    except tomllib.TOMLDecodeError:
        pass  # Unquoted strings are convenient for enum settings on the CLI.
    return key, value
