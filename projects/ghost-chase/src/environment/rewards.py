"""Reward calculation for Ghost Chase reinforcement learning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.config import Config, DEFAULT_CONFIG
from .environment import StepEvents
from .physics import clamp
from .entities import (
    GameState,
    RunnerOutcome,
    TerminationReason,
)


# Reward representation
@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    """
    Individual reward components for debugging and evaluation.
    """

    time: float = 0.0
    apples: float = 0.0
    obstacles: float = 0.0
    distance: float = 0.0
    terminal: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.time
            + self.apples
            + self.obstacles
            + self.distance
            + self.terminal
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "time": self.time,
            "apples": self.apples,
            "obstacles": self.obstacles,
            "distance": self.distance,
            "terminal": self.terminal,
            "total": self.total,
        }


# Distance shaping
def _distance_reward(
    distance_change: float,
    weight: float,
    config: Config,
) -> float:
    rewards = config.rewards

    value = (
        weight
        * distance_change
        / rewards.distance_normalization
    )

    return clamp(
        value,
        -rewards.distance_reward_clip,
        rewards.distance_reward_clip,
    )


def runner_distance_reward(
    previous: GameState,
    current: GameState,
    runner_id: str,
    config: Config = DEFAULT_CONFIG,
) -> float:
    """Reward increasing distance from the ghost."""

    if previous.ghost is None or current.ghost is None:
        return 0.0

    old_runner = previous.get_runner(runner_id)
    new_runner = current.get_runner(runner_id)

    old_distance = old_runner.position.distance_to(
        previous.ghost.position
    )

    new_distance = new_runner.position.distance_to(
        current.ghost.position
    )

    return _distance_reward(
        new_distance - old_distance,
        config.rewards.runner_distance_weight,
        config,
    )


def ghost_distance_reward(
    previous: GameState,
    current: GameState,
    config: Config = DEFAULT_CONFIG,
) -> float:
    """
    Reward reducing distance to the nearest runner.

    Use the same runner set before and after the decision.
    A captured runner remains relevant to the final
    distance calculation.
    """

    if previous.ghost is None or current.ghost is None:
        return 0.0

    runner_ids = tuple(
        runner.entity_id
        for runner in previous.active_runners
    )

    if not runner_ids:
        return 0.0

    old_distance = min(
        previous.ghost.position.distance_to(
            previous.get_runner(runner_id).position
        )
        for runner_id in runner_ids
    )

    new_distance = min(
        current.ghost.position.distance_to(
            current.get_runner(runner_id).position
        )
        for runner_id in runner_ids
    )

    return _distance_reward(
        old_distance - new_distance,
        config.rewards.ghost_distance_weight,
        config,
    )


# Terminal rewards
def runner_terminal_reward(
    state: GameState,
    runner_id: str,
    config: Config = DEFAULT_CONFIG,
) -> float:
    """Calculate the runner's terminal objective reward."""

    if state.get_runner(runner_id).escaped:
        return config.rewards.runner_escape_reward
    result = state.result

    if result is None:
        return 0.0

    outcome = result.outcome_for_runner(runner_id)

    if outcome is RunnerOutcome.ABORTED:
        return 0.0

    if outcome is RunnerOutcome.DRAW:
        return config.rewards.runner_draw_reward

    if result.reason is TerminationReason.ESCAPE_EXPIRED:
        return config.rewards.runner_escape_failure_penalty
    if outcome is RunnerOutcome.LOSS:
        return config.rewards.runner_capture_penalty

    if result.reason is TerminationReason.TIMEOUT:
        return config.rewards.runner_timeout_reward

    if result.reason is TerminationReason.CAPTURE:
        return config.rewards.runner_opponent_captured_reward

    return 0.0


def ghost_terminal_reward(
    state: GameState,
    config: Config = DEFAULT_CONFIG,
) -> float:
    """Calculate the ghost's terminal objective reward."""

    if state.ghost is None or state.result is None:
        return 0.0

    if state.result.reason is TerminationReason.CAPTURE:
        # Award a capture reward once, even if both
        # runners were captured simultaneously.
        return config.rewards.ghost_capture_reward

    if state.result.reason in (TerminationReason.ESCAPED, TerminationReason.ESCAPE_EXPIRED):
        return config.rewards.ghost_escape_failure_penalty

    if state.result.reason is TerminationReason.TIMEOUT:
        return config.rewards.ghost_timeout_penalty

    return 0.0


# Reward aggregation
def calculate_reward_breakdowns(
    previous: GameState,
    current: GameState,
    events: Sequence[StepEvents],
    config: Config = DEFAULT_CONFIG,
) -> dict[str, RewardBreakdown]:
    """
    Calculate rewards for one agent decision.

    A decision may contain multiple simulation ticks.

    Time rewards are proportional to executed ticks.
    Collision events are counted exactly once.
    Distance shaping is applied once per decision.
    Terminal rewards are applied once at episode completion.
    """

    if previous.is_finished:
        raise ValueError(
            "Cannot calculate a transition from a finished match."
        )

    elapsed_ticks = current.tick - previous.tick

    if elapsed_ticks <= 0:
        raise ValueError(
            "A reward transition must advance simulation time."
        )

    if previous.simulation_hz != current.simulation_hz:
        raise ValueError(
            "Simulation frequency changed during transition."
        )

    if previous.simulation_hz != config.game.simulation_hz:
        raise ValueError(
            "Simulation frequency does not match configuration."
        )

    expected_ticks = tuple(
        range(previous.tick + 1, current.tick + 1)
    )

    actual_ticks = tuple(
        event.tick
        for event in events
    )

    if actual_ticks != expected_ticks:
        raise ValueError(
            "Reward events must cover every executed tick "
            "exactly once and in chronological order."
        )

    decision_fraction = (
        (current.instant_tick - previous.tick)
        / config.game.ticks_per_decision
    )

    apple_counts: dict[str, int] = {}
    obstacle_counts: dict[str, int] = {}

    for step_events in events:
        for event in step_events.collected_apples:
            apple_counts[event.entity_id] = (
                apple_counts.get(event.entity_id, 0) + 1
            )

        for event in step_events.obstacle_collisions:
            obstacle_counts[event.entity_id] = (
                obstacle_counts.get(event.entity_id, 0) + 1
            )

    breakdowns: dict[str, RewardBreakdown] = {}

    # --------------------------------------------------------
    # Runner rewards
    # --------------------------------------------------------

    for runner in previous.active_runners:
        entity_id = runner.entity_id

        personal_fraction = decision_fraction
        finished = current.get_runner(entity_id)
        if finished.escaped:
            personal_fraction = (finished.escaped_at - previous.tick) / config.game.ticks_per_decision
        progress = 0.0
        if previous.door and config.rewards.exit_progress_weight:
            # Difference of a bounded potential. Horizontal progress is monotone.
            def potential(x):
                dx = max(0.0, previous.door.x - x)
                return 1 / (1 + dx / config.world.generation_lookahead)
            progress = config.rewards.exit_progress_weight * (
                potential(current.get_runner(entity_id).x) - potential(runner.x))
        breakdowns[entity_id] = RewardBreakdown(
            time=(
                config.rewards.runner_survival_reward
                * personal_fraction
            ),

            apples=(
                apple_counts.get(entity_id, 0)
                * config.rewards.runner_apple_reward
            ),

            obstacles=(
                obstacle_counts.get(entity_id, 0)
                * config.rewards.runner_obstacle_penalty
            ),

            distance=progress + runner_distance_reward(
                previous,
                current,
                entity_id,
                config,
            ),

            terminal=runner_terminal_reward(
                current,
                entity_id,
                config,
            ),
        )

    # --------------------------------------------------------
    # Ghost reward
    # --------------------------------------------------------

    if previous.ghost is not None:
        entity_id = previous.ghost.entity_id

        breakdowns[entity_id] = RewardBreakdown(
            time=(
                config.rewards.ghost_time_penalty
                * decision_fraction
            ),

            apples=(
                apple_counts.get(entity_id, 0)
                * config.rewards.ghost_apple_reward
            ),

            obstacles=0.0,

            distance=ghost_distance_reward(
                previous,
                current,
                config,
            ),

            terminal=ghost_terminal_reward(
                current,
                config,
            ),
        )

    return breakdowns


def calculate_rewards(
    previous: GameState,
    current: GameState,
    events: Sequence[StepEvents],
    config: Config = DEFAULT_CONFIG,
) -> dict[str, float]:
    """Return the total scalar reward for each agent."""

    breakdowns = calculate_reward_breakdowns(
        previous,
        current,
        events,
        config,
    )

    return {
        entity_id: breakdown.total
        for entity_id, breakdown in breakdowns.items()
    }

def runner_return_ceiling(config, gamma):
    """Conservative upper bound from section spacing, swept pickup reach and positive rewards."""
    import math
    if not 0 <= gamma < 1:
        raise ValueError("A discounted ceiling requires gamma below one.")
    world, physics, r = config.world, config.physics, config.rewards
    spacing = world.section_spacing_min - (world.obstacle_width_max-world.obstacle_width_min)/2
    if spacing <= 0:
        # Leading edges are still separated by section_spacing_min. Inflate reach by the
        # entire variation in apple center offsets when counting possible sections.
        spacing = world.section_spacing_min
        width_slack = (world.obstacle_width_max-world.obstacle_width_min)/2
    else:
        width_slack = 0.
    pickup_span = 2*(physics.runner_radius+physics.apple_radius) + width_slack
    dx = physics.runner_base_speed*physics.max_speed_multiplier/config.game.agent_decision_hz
    block = max(1, math.ceil((spacing-pickup_span)/dx)-1)
    sections = 1 + math.floor((block*dx+pickup_span)/spacing)
    apples = sections*world.max_apples_per_section*r.runner_apple_reward if world.apple_probability else 0.
    terminal = max(r.runner_escape_reward,r.runner_timeout_reward,r.runner_opponent_captured_reward,r.runner_draw_reward)
    return ((r.runner_survival_reward+r.distance_reward_clip)/(1-gamma)
            + apples/(1-gamma**block) + terminal + r.exit_progress_weight)
