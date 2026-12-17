"""Validated runner environments and independent procedural map seed ranges."""

from dataclasses import replace

from src.config import create_config
from src.environment.multi_agent_wrapper import GhostChaseSingleAgentEnv
from src.game_modes.controllers import ScriptedGhostController

DIFFICULTIES = {
    "R1": ("easy",),
    "R2": ("normal",),
    "R3": ("normal",),
    "R4": ("easy", "normal"),
    "R5": ("easy", "normal", "hard"),
}
SEED_SPAN = 2**30


def evaluation_seeds(seed, count, split):
    if split not in ("validation", "test") or not 1 <= count <= SEED_SPAN:
        raise ValueError("Invalid evaluation split or count.")
    offset = SEED_SPAN if split == "validation" else 2 * SEED_SPAN
    return [offset + (seed + i) % SEED_SPAN for i in range(count)]


def solo_navigation(config, seconds, apple_probability):
    """Remove action-independent time and timeout rewards in solo navigation practice."""
    return replace(
        config,
        game=replace(config.game, match_duration_seconds=seconds),
        world=replace(config.world, apple_probability=apple_probability),
        rewards=replace(config.rewards, runner_survival_reward=0., runner_timeout_reward=0.),
    )


def runner_config(stage, difficulty, variant=0, overrides=None):
    if difficulty not in DIFFICULTIES[stage] or variant not in (0, 1):
        raise ValueError("Invalid stage environment.")
    config = create_config(difficulty)
    if stage in ("R1", "R2", "R3"):
        # In solo play time and timeout reward are identical for every policy.
        seconds = {"R1": 16, "R2": 24, "R3": 30}[stage]
        apples = 0.85 if stage == "R3" else 0.0
        config = solo_navigation(config, seconds, apples)
    if stage == "R5" and variant:
        config = replace(
            config,
            game=replace(
                config.game, initial_ghost_distance=config.game.initial_ghost_distance * 0.9
            ),
            world=replace(
                config.world,
                boundary_probability=0.75,
                section_spacing_max=config.world.section_spacing_max + 30,
            ),
        )
    if overrides:
        if set(overrides) - {"game", "world", "physics", "rewards"}:
            raise ValueError("Unknown curriculum configuration group.")
        groups = {
            name: replace(getattr(config, name), **values) for name, values in overrides.items()
        }
        config = replace(config, **groups)
    return config


def make_env(stage, difficulty, variant=0, max_decisions=None, *, overrides=None):
    config = runner_config(stage, difficulty, variant, overrides)
    chase = stage in ("R4", "R5")
    opponents = {"ghost_0": ScriptedGhostController(config)} if chase else {}
    return GhostChaseSingleAgentEnv(
        config,
        learner_id="runner_0",
        runner_count=1,
        include_ghost=chase,
        opponents=opponents,
        max_decisions=max_decisions,
    )


def fair_skill_config(config, stage):
    """Short, pursuit-free practice shares the legacy solo curriculum's reward rules."""
    if stage not in ("R1", "R2"):
        return config
    config = replace(config, escape=replace(config.escape, enabled=False))
    apples = 0. if stage == "R1" else config.world.apple_probability
    return solo_navigation(config, 30, apples)
