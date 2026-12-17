"""Gymnasium and PettingZoo interfaces for Ghost Chase."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Mapping

from gymnasium import spaces
from pettingzoo import ParallelEnv

from src.config import Config, DEFAULT_CONFIG
from .observations import (
    OBSERVATION_HIGH,
    OBSERVATION_LOW,
    OBSERVATION_SHAPE,
    OBSERVATION_VERSION,
    encode_observation,
)
from .entities import (
    Action,
    TerminationReason,
)
from .environment import (
    GhostChaseEnvironment,
    StepEvents,
)
from .rewards import (
    calculate_reward_breakdowns,
)

import gymnasium as gym
import numpy as np
import operator
import random


if TYPE_CHECKING:
    from src.game_modes.controllers import Controller


# Shared action validation
def _coerce_action(value: Any) -> Action:
    """Convert Python or NumPy integer actions into Action."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            "Boolean actions are not permitted."
        )

    try:
        return Action(
            operator.index(value)
        )

    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid discrete action: {value!r}"
        ) from exc


# PettingZoo parallel environment
class GhostChaseParallelEnv(ParallelEnv):
    """
    Parallel multi-agent reinforcement learning environment.

    All agents act simultaneously.

    Each step represents one agent decision, normally
    consisting of four simulation ticks.

    Rendering is intentionally unsupported here.
    """

    metadata = {
        "name": "ghost_chase_v0",
        "render_modes": [],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
        *,
        runner_count: int = 2,
        include_ghost: bool = True,
        max_decisions: int | None = None,
    ) -> None:
        super().__init__()

        if max_decisions is not None:
            if (
                type(max_decisions) is not int
                or max_decisions <= 0
            ):
                raise ValueError(
                    "max_decisions must be a positive integer."
                )

        self.config = config
        self.max_decisions = max_decisions

        self.render_mode = None

        self.simulation = GhostChaseEnvironment(
            config,
            runner_count=runner_count,
            include_ghost=include_ghost,
        )

        self.possible_agents = [
            f"runner_{index}"
            for index in range(runner_count)
        ]

        if include_ghost:
            self.possible_agents.append("ghost_0")

        self.agents: list[str] = []

        self.observation_spaces = {
            agent_id: spaces.Box(
                low=OBSERVATION_LOW,
                high=OBSERVATION_HIGH,
                shape=OBSERVATION_SHAPE,
                dtype=np.float32,
            )
            for agent_id in self.possible_agents
        }

        self.action_spaces = {
            agent_id: spaces.Discrete(
                len(Action)
            )
            for agent_id in self.possible_agents
        }

        self._seed_rng = random.Random()

        self.episode_seed: int | None = None

        self.decision_count = 0

        self.last_events: tuple[StepEvents, ...] = ()

    # ========================================================
    # Spaces
    # ========================================================

    def observation_space(
        self,
        agent: str,
    ) -> spaces.Box:
        return self.observation_spaces[agent]

    def action_space(
        self,
        agent: str,
    ) -> spaces.Discrete:
        return self.action_spaces[agent]

    # ========================================================
    # Observations
    # ========================================================

    def observe(self, agent: str) -> np.ndarray:
        """Return the current numerical observation."""

        if agent not in self.possible_agents:
            raise KeyError(f"Unknown agent: {agent}")

        return encode_observation(
            self.simulation.get_observation(agent),
            self.config,
            pursuit=self.simulation.pursuit,
        )

    # ========================================================
    # Reset
    # ========================================================

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, dict[str, Any]],
    ]:
        """
        Initialize a new reinforcement learning episode.

        Explicit seeds reproduce the same simulation.
        Unseeded resets draw from an independent RNG.
        """

        if seed is not None:
            self._seed_rng.seed(seed)

            self.episode_seed = seed

        else:
            self.episode_seed = (
                self._seed_rng.getrandbits(32)
            )

        state = self.simulation.reset(
            seed=self.episode_seed, gate_practice=bool(options and options.get("gate_practice")),
            varied_gate=bool(options and options.get("varied_gate"))
        )

        self.agents = list(
            self.simulation.active_entity_ids
        )

        self.decision_count = 0
        self.last_events = ()

        # Seed spaces independently. Sampling from one
        # agent's action space does not modify another.
        space_rng = random.Random(
            self.episode_seed
        )

        for agent_id in self.possible_agents:
            self.action_spaces[agent_id].seed(
                space_rng.getrandbits(32)
            )

            self.observation_spaces[agent_id].seed(
                space_rng.getrandbits(32)
            )

        observations = {
            agent_id: self.observe(agent_id)
            for agent_id in self.agents
        }

        infos = {
            agent_id: {
                "tick": state.tick,
                "challenge_seconds": self.config.game.match_duration_seconds,
                "decision": 0,
                "episode_seed": self.episode_seed,
                "observation_version": OBSERVATION_VERSION,
            }
            for agent_id in self.agents
        }

        # Reserved for future curriculum options.
        # Unknown options currently have no effect.
        return observations, infos

    # ========================================================
    # Action validation
    # ========================================================

    def _validate_actions(
        self,
        actions: Mapping[str, int | Action],
    ) -> dict[str, Action]:
        if not isinstance(actions, Mapping):
            raise TypeError(
                "Actions must be a mapping."
            )

        expected = set(self.agents)
        provided = set(actions)

        if expected != provided:
            missing = expected - provided
            unexpected = provided - expected

            raise ValueError(
                f"Missing actions: {sorted(missing)}. "
                f"Unexpected actions: "
                f"{sorted(unexpected, key=str)}."
            )

        return {
            agent_id: _coerce_action(
                actions[agent_id]
            )
            for agent_id in self.agents
        }

    # ========================================================
    # Step
    # ========================================================

    def step(
        self,
        actions: Mapping[str, int | Action],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """
        Advance one simultaneous multi-agent decision.

        Returns:
            observations
            rewards
            terminations
            truncations
            infos
        """

        if not self.agents:
            raise RuntimeError(
                "No active agents. Call reset() first."
            )

        validated = self._validate_actions(actions)

        # Preserve the agents participating in this
        # transition, including those who may terminate.
        acting_agents = tuple(self.agents)

        previous = self.simulation.get_state()

        events: list[StepEvents] = []

        current = previous

        # ----------------------------------------------------
        # 1. Repeat the selected actions.
        # ----------------------------------------------------

        retired = {}
        period = self.config.game.ticks_per_decision
        for _ in range(period - previous.tick % period):
            current, step_events = (
                self.simulation.step(validated)
            )

            events.append(step_events)

            if current.is_finished:
                break
            if step_events.escapes:
                # Save each personal terminal transition at entry. Survivors hold
                # their original action until the normal decision boundary.
                partial = calculate_reward_breakdowns(previous, current, events, self.config)
                for entry in step_events.escapes:
                    key = entry.entity_id
                    retired[key] = (self.observe(key), partial[key], current.tick)
                    validated.pop(key)

        self.last_events = tuple(events)

        self.decision_count += 1

        # ----------------------------------------------------
        # 2. Calculate aggregated rewards.
        # ----------------------------------------------------

        breakdowns = calculate_reward_breakdowns(
            previous,
            current,
            events,
            self.config,
        )

        for key, (_, personal_reward, _) in retired.items():
            breakdowns[key] = personal_reward

        rewards = {
            agent_id: float(
                breakdowns[agent_id].total
            )
            for agent_id in acting_agents
        }

        # ----------------------------------------------------
        # 3. Determine termination and truncation.
        # ----------------------------------------------------

        result = current.result

        aborted = (
            result is not None
            and result.reason is TerminationReason.ABORTED
        )

        terminated = (
            current.is_finished
            and not aborted
        )

        decision_limit_reached = (
            self.max_decisions is not None
            and self.decision_count >= self.max_decisions
        )

        truncated = (
            not terminated
            and (
                aborted
                or decision_limit_reached
            )
        )

        terminations = {
            agent_id: bool(terminated or (agent_id.startswith("runner") and current.get_runner(agent_id).escaped))
            for agent_id in acting_agents
        }

        truncations = {
            agent_id: bool(truncated and not terminations[agent_id])
            for agent_id in acting_agents
        }

        # ----------------------------------------------------
        # 4. Collect final observations and metadata.
        # ----------------------------------------------------

        observations = {
            agent_id: retired[agent_id][0] if agent_id in retired else self.observe(agent_id)
            for agent_id in acting_agents
        }

        reason = None

        if result is not None:
            reason = result.reason.value

        elif truncated:
            reason = "decision_limit"

        infos: dict[str, dict[str, Any]] = {}

        for agent_id in acting_agents:
            runner_outcome = None
            ghost_succeeded = None

            if result is not None:
                if agent_id in result.runner_ids:
                    runner_outcome = (
                        result.outcome_for_runner(
                            agent_id
                        ).value
                    )

                elif agent_id == "ghost_0":
                    ghost_succeeded = (
                        result.ghost_succeeded
                    )

            escaped = agent_id.startswith("runner") and current.get_runner(agent_id).escaped
            final_tick = retired[agent_id][2] if agent_id in retired else current.tick
            elapsed = (current.get_runner(agent_id).escaped_at / current.simulation_hz
                       if escaped else current.result.elapsed_seconds if current.result else current.elapsed_seconds)
            infos[agent_id] = {
                "tick": final_tick,
                "decision": self.decision_count,
                "executed_ticks": final_tick - previous.tick,
                "elapsed_seconds": elapsed,

                "episode_seed": self.episode_seed,

                "observation_version": OBSERVATION_VERSION,

                "termination_reason": "escaped" if escaped else reason,
                "runner_outcome": "win" if escaped else runner_outcome,
                "ghost_succeeded": ghost_succeeded,

                "apples_collected": sum(
                    event.entity_id == agent_id
                    for step_events in events
                    for event in step_events.collected_apples
                ),

                "obstacles_hit": sum(
                    event.entity_id == agent_id
                    for step_events in events
                    for event in step_events.obstacle_collisions
                ),

                "reward_breakdown": (
                    breakdowns[agent_id].as_dict()
                ),
            }

        # ----------------------------------------------------
        # 5. Retire agents at the end of the episode.
        # ----------------------------------------------------

        if terminated or truncated:
            self.agents = []
        elif current.door:
            self.agents = list(self.simulation.active_entity_ids)

        return (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        )

    # ========================================================
    # Lifecycle
    # ========================================================

    def render(self) -> None:
        """
        Rendering is handled by the independent graphics engine.
        """

        return None

    def close(self) -> None:
        if self.agents:
            self.simulation.abort()

        self.agents = []


# Gymnasium single-agent adapter
class GhostChaseSingleAgentEnv(gym.Env):
    """
    Train one agent while other agents use fixed controllers.

    Opponent controllers consume structured EntityObservation
    objects and return actions.

    Scripted controllers and frozen neural network policies
    can both implement that interface.
    """

    metadata = {
        "render_modes": [],
    }

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
        *,
        learner_id: str = "runner_0",
        runner_count: int = 1,
        include_ghost: bool = False,
        opponents: Mapping[str, Controller] | None = None,
        max_decisions: int | None = None,
    ) -> None:
        super().__init__()

        self.config = config
        self.learner_id = learner_id

        self.render_mode = None

        self.parallel_env = GhostChaseParallelEnv(
            config,
            runner_count=runner_count,
            include_ghost=include_ghost,
            max_decisions=max_decisions,
        )

        if learner_id not in self.parallel_env.possible_agents:
            raise ValueError(
                f"Unknown learning agent: {learner_id}"
            )

        self.opponents = dict(
            opponents or {}
        )

        required_opponents = (
            set(self.parallel_env.possible_agents)
            - {learner_id}
        )

        if set(self.opponents) != required_opponents:
            raise ValueError(
                "A controller must be provided for every "
                "non-learning agent. "
                f"Expected: {sorted(required_opponents)}. "
                f"Received: {sorted(self.opponents)}."
            )

        for agent_id, controller in self.opponents.items():
            if not callable(
                getattr(controller, "select_action", None)
            ):
                raise TypeError(
                    f"Invalid controller for {agent_id}."
                )

        self.observation_space = (
            self.parallel_env.observation_space(
                learner_id
            )
        )

        self.action_space = (
            self.parallel_env.action_space(
                learner_id
            )
        )

        self._needs_reset = True

    @property
    def simulation(self) -> GhostChaseEnvironment:
        return self.parallel_env.simulation

    # ========================================================
    # Reset
    # ========================================================

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Initialize an episode and return the learner observation.
        """

        super().reset(seed=seed)

        # Use Gymnasium's RNG to derive the episode seed.
        # Repeated reset(seed=X) calls are deterministic.
        episode_seed = int(
            self.np_random.integers(
                0,
                2**32,
                dtype=np.uint64,
            )
        )

        # Keep default Gymnasium reset behavior. Experiments may supply a map
        # seed directly so train, validation and test worlds are disjoint.
        if options and "world_seed" in options:
            episode_seed = options["world_seed"]
            if type(episode_seed) is not int or not 0 <= episode_seed < 2**32:
                raise ValueError("world_seed must be an unsigned 32-bit integer.")

        observations, infos = self.parallel_env.reset(
            seed=episode_seed,
            options=options,
        )

        self._needs_reset = False

        return (
            observations[self.learner_id],
            infos[self.learner_id],
        )

    # ========================================================
    # Step
    # ========================================================

    def step(
        self,
        action: int | Action,
    ) -> tuple[
        np.ndarray,
        float,
        bool,
        bool,
        dict[str, Any],
    ]:
        """
        Advance the learning agent and all frozen opponents.
        """

        if self._needs_reset:
            raise RuntimeError(
                "Call reset() before stepping the environment."
            )

        learner_action = _coerce_action(action)

        actions = {
            self.learner_id: learner_action,
        }

        # Collect all opponent actions from the same
        # initial simulation state.
        for agent_id in self.parallel_env.agents:
            if agent_id == self.learner_id:
                continue

            observation = (
                self.simulation.get_observation(
                    agent_id
                )
            )

            controller = self.opponents[agent_id]

            actions[agent_id] = _coerce_action(
                controller.select_action(observation)
            )

        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = self.parallel_env.step(actions)

        terminated = terminations[self.learner_id]
        truncated = truncations[self.learner_id]

        self._needs_reset = (
            terminated or truncated
        )

        return (
            observations[self.learner_id],
            rewards[self.learner_id],
            terminated,
            truncated,
            infos[self.learner_id],
        )

    # ========================================================
    # Lifecycle
    # ========================================================

    def render(self) -> None:
        return None

    def close(self) -> None:
        self.parallel_env.close()

        self._needs_reset = True
