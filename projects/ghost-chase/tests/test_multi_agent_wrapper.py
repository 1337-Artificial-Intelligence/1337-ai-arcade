"""Tests for the PettingZoo and Gymnasium integration."""

from dataclasses import replace

import numpy as np
import pytest

from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from src.config import DEFAULT_CONFIG

from src.environment import (
    Action,
    SpeedModifier,
    Vector2,
)

from src.environment.multi_agent_wrapper import (
    GhostChaseParallelEnv,
    GhostChaseSingleAgentEnv,
)

from src.environment.observations import (
    OBSERVATION_SHAPE,
)

from src.game_modes.controllers import (
    ScriptedGhostController,
    ScriptedRunnerController,
)


CONFIG = DEFAULT_CONFIG

TICKS = CONFIG.game.ticks_per_decision


# ============================================================
# Helpers
# ============================================================


def stay_actions(env):
    return {
        agent_id: Action.STAY
        for agent_id in env.agents
    }


def short_config():
    return replace(
        CONFIG,
        game=replace(
            CONFIG.game,
            match_duration_seconds=1,
        ),
    )


@pytest.fixture
def parallel():
    env = GhostChaseParallelEnv()

    env.reset(seed=42)

    yield env

    env.close()


@pytest.fixture
def single():
    env = GhostChaseSingleAgentEnv()

    env.reset(seed=42)

    yield env

    env.close()


class CountingController:
    """Test controller that records decision calls."""

    def __init__(self):
        self.calls = 0

    def select_action(self, observation):
        self.calls += 1

        return Action.STAY


# ============================================================
# Parallel environment
# ============================================================


class TestParallelInitialization:

    @pytest.mark.parametrize(
        ("runner_count", "include_ghost", "expected"),
        [
            (1, False, ["runner_0"]),
            (1, True, ["runner_0", "ghost_0"]),
            (2, False, ["runner_0", "runner_1"]),
            (
                2,
                True,
                ["runner_0", "runner_1", "ghost_0"],
            ),
        ],
    )
    def test_agent_configurations(
        self,
        runner_count,
        include_ghost,
        expected,
    ):
        env = GhostChaseParallelEnv(
            runner_count=runner_count,
            include_ghost=include_ghost,
        )

        observations, infos = env.reset(seed=42)

        assert env.agents == expected
        assert env.possible_agents == expected

        assert set(observations) == set(expected)
        assert set(infos) == set(expected)

        env.close()

    def test_observation_spaces(self, parallel):
        for agent in parallel.agents:
            space = parallel.observation_space(agent)

            assert space.shape == OBSERVATION_SHAPE

            assert space.dtype == np.float32

            assert space.contains(
                parallel.observe(agent)
            )

    def test_action_spaces(self, parallel):
        for agent in parallel.agents:
            space = parallel.action_space(agent)

            assert space.n == 3

            assert space.contains(0)
            assert space.contains(1)
            assert space.contains(2)

            assert not space.contains(3)

    def test_spaces_are_stable_objects(self, parallel):
        for agent in parallel.agents:
            assert (
                parallel.observation_space(agent)
                is parallel.observation_space(agent)
            )

            assert (
                parallel.action_space(agent)
                is parallel.action_space(agent)
            )

    def test_reset_seed_determinism(self, parallel):
        first, _ = parallel.reset(seed=1337)
        second, _ = parallel.reset(seed=1337)

        for agent in parallel.agents:
            np.testing.assert_array_equal(
                first[agent],
                second[agent],
            )

    def test_action_sampling_is_seeded(self, parallel):
        parallel.reset(seed=42)

        first = [
            parallel.action_space("runner_0").sample()
            for _ in range(20)
        ]

        parallel.reset(seed=42)

        second = [
            parallel.action_space("runner_0").sample()
            for _ in range(20)
        ]

        assert first == second

    @pytest.mark.parametrize(
        "limit",
        [0, -1, 1.5, True],
    )
    def test_invalid_decision_limit(self, limit):
        with pytest.raises(ValueError):
            GhostChaseParallelEnv(
                max_decisions=limit,
            )


class TestParallelStep:

    def test_step_before_reset(self):
        env = GhostChaseParallelEnv()

        with pytest.raises(RuntimeError):
            env.step({})

    def test_action_repetition(self, parallel):
        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = parallel.step(
            stay_actions(parallel)
        )

        assert parallel.simulation.state.tick == TICKS

        assert parallel.decision_count == 1
        assert len(parallel.last_events) == TICKS

        for agent in parallel.agents:
            assert infos[agent]["executed_ticks"] == TICKS

            assert parallel.observation_space(
                agent
            ).contains(observations[agent])

            assert isinstance(rewards[agent], float)

            assert not terminations[agent]
            assert not truncations[agent]

    def test_actions_held_for_all_ticks(self, parallel):
        previous = parallel.simulation.state.runners[0]

        actions = stay_actions(parallel)

        actions["runner_0"] = Action.MOVE_UP

        parallel.step(actions)

        current = parallel.simulation.state.runners[0]

        expected_y = (
            previous.y
            - previous.vertical_speed
            * CONFIG.game.delta_time
            * TICKS
        )

        assert current.y == pytest.approx(expected_y)

    def test_numpy_integer_actions(self, parallel):
        actions = {
            agent: np.int64(1)
            for agent in parallel.agents
        }

        parallel.step(actions)

        assert parallel.decision_count == 1

    @pytest.mark.parametrize(
        "value",
        [
            -1,
            3,
            True,
            np.bool_(True),
            1.0,
            None,
            "up",
        ],
    )
    def test_invalid_actions(self, parallel, value):
        previous = parallel.simulation.state

        actions = stay_actions(parallel)

        actions["runner_0"] = value

        with pytest.raises(ValueError):
            parallel.step(actions)

        assert parallel.simulation.state is previous
        assert parallel.decision_count == 0

    def test_missing_actions(self, parallel):
        with pytest.raises(ValueError):
            parallel.step({
                "runner_0": Action.STAY,
            })

        assert parallel.simulation.state.tick == 0

    def test_unknown_actions(self, parallel):
        actions = stay_actions(parallel)

        actions["unknown"] = Action.STAY

        with pytest.raises(ValueError):
            parallel.step(actions)

        assert parallel.simulation.state.tick == 0

    def test_reward_breakdown_matches_scalar(self, parallel):
        _, rewards, _, _, infos = parallel.step(
            stay_actions(parallel)
        )

        for agent_id, reward in rewards.items():
            breakdown = infos[agent_id][
                "reward_breakdown"
            ]

            assert breakdown["total"] == (
                pytest.approx(reward)
            )

    def test_action_order_independence(self):
        first = GhostChaseParallelEnv()
        second = GhostChaseParallelEnv()

        first.reset(seed=42)
        second.reset(seed=42)

        actions = {
            "runner_0": Action.MOVE_UP,
            "runner_1": Action.MOVE_DOWN,
            "ghost_0": Action.STAY,
        }

        a = first.step(actions)

        b = second.step(
            dict(reversed(list(actions.items())))
        )

        for agent in actions:
            np.testing.assert_array_equal(
                a[0][agent],
                b[0][agent],
            )

        assert a[1:] == b[1:]

        first.close()
        second.close()


# ============================================================
# Termination and truncation
# ============================================================


class TestEpisodeCompletion:

    def test_timeout_is_termination(self):
        env = GhostChaseParallelEnv(
            short_config(),
            runner_count=1,
            include_ghost=False,
        )

        env.reset(seed=42)

        while env.agents:
            result = env.step(
                stay_actions(env)
            )

        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = result

        assert terminations["runner_0"] is True
        assert truncations["runner_0"] is False

        assert observations["runner_0"][7] == 0.0

        assert infos["runner_0"][
            "termination_reason"
        ] == "timeout"

        assert infos["runner_0"][
            "runner_outcome"
        ] == "win"

        assert infos["runner_0"][
            "reward_breakdown"
        ]["terminal"] == 20.0

        assert not env.agents

        env.close()

    def test_external_limit_is_truncation(self):
        env = GhostChaseParallelEnv(
            max_decisions=1,
        )

        env.reset(seed=42)

        _, _, terms, truncs, infos = env.step(
            stay_actions(env)
        )

        assert not any(terms.values())
        assert all(truncs.values())

        for info in infos.values():
            assert info[
                "termination_reason"
            ] == "decision_limit"

            assert info[
                "reward_breakdown"
            ]["terminal"] == 0.0

        # External interruption does not create a
        # false timeout or capture in the simulation.
        assert env.simulation.state.result is None
        assert not env.agents

        env.close()

    def test_natural_termination_precedes_external_limit(self):
        env = GhostChaseParallelEnv(
            short_config(),
            runner_count=1,
            include_ghost=False,
            max_decisions=15,
        )

        env.reset(seed=42)

        while env.agents:
            _, _, terms, truncs, _ = env.step(
                stay_actions(env)
            )

        assert all(terms.values())
        assert not any(truncs.values())

        env.close()

    def test_capture_stops_action_repetition_early(self, parallel):
        state = parallel.simulation.state

        ghost = replace(
            state.ghost,
            position=Vector2(100.0, 360.0),
            boost=SpeedModifier(1.35, 100),
        )

        first = replace(
            state.runners[0],
            position=Vector2(134.25, 360.0),
        )

        second = replace(
            state.runners[1],
            position=Vector2(400.0, 360.0),
        )

        # Controlled white-box capture scenario.
        parallel.simulation._state = replace(
            state,
            runners=(first, second),
            ghost=ghost,
            obstacles=(),
            apples=(),
        )

        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = parallel.step(
            stay_actions(parallel)
        )

        assert parallel.simulation.state.tick == 1

        assert len(parallel.last_events) == 1

        assert all(terminations.values())
        assert not any(truncations.values())

        assert not parallel.agents

        assert observations["runner_0"][8] == 0.0
        assert observations["runner_1"][8] == 1.0

        assert infos["runner_0"][
            "reward_breakdown"
        ]["terminal"] == -20.0

        assert infos["runner_1"][
            "reward_breakdown"
        ]["terminal"] == 20.0

        assert infos["ghost_0"][
            "reward_breakdown"
        ]["terminal"] == 20.0

        # Every participating agent receives its final
        # transition before it is removed from env.agents.
        assert set(observations) == set(
            parallel.possible_agents
        )

        assert set(rewards) == set(
            parallel.possible_agents
        )

    def test_reset_after_truncation(self):
        env = GhostChaseParallelEnv(
            max_decisions=1,
        )

        env.reset(seed=42)
        env.step(stay_actions(env))

        assert not env.agents

        observations, _ = env.reset(seed=42)

        assert env.agents == env.possible_agents
        assert env.decision_count == 0
        assert len(observations) == 3

        env.close()

    def test_step_after_completion_requires_reset(self):
        env = GhostChaseParallelEnv(
            max_decisions=1,
        )

        env.reset(seed=42)
        env.step(stay_actions(env))

        with pytest.raises(RuntimeError):
            env.step({})

        env.close()


# ============================================================
# Gymnasium single-agent environment
# ============================================================


class TestSingleAgentEnvironment:

    def test_runner_only_reset(self, single):
        observation, info = single.reset(seed=42)

        assert single.observation_space.contains(
            observation
        )

        assert info["tick"] == 0

        assert single.learner_id == "runner_0"

        assert single.parallel_env.agents == [
            "runner_0",
        ]

    def test_single_agent_step(self, single):
        observation, reward, term, trunc, info = (
            single.step(Action.STAY)
        )

        assert single.observation_space.contains(
            observation
        )

        assert isinstance(reward, float)

        assert not term
        assert not trunc

        assert info["executed_ticks"] == TICKS

        assert reward == pytest.approx(0.01)

    def test_seeded_reset(self, single):
        first, first_info = single.reset(seed=42)

        second, second_info = single.reset(seed=42)

        np.testing.assert_array_equal(
            first,
            second,
        )

        assert first_info == second_info

    def test_invalid_learner(self):
        with pytest.raises(ValueError):
            GhostChaseSingleAgentEnv(
                learner_id="ghost_0",
                include_ghost=False,
            )

    def test_missing_opponent_controller(self):
        with pytest.raises(ValueError):
            GhostChaseSingleAgentEnv(
                include_ghost=True,
                opponents={},
            )

    def test_runner_against_scripted_ghost(self):
        env = GhostChaseSingleAgentEnv(
            learner_id="runner_0",
            runner_count=1,
            include_ghost=True,
            opponents={
                "ghost_0": ScriptedGhostController(
                    CONFIG
                ),
            },
        )

        env.reset(seed=42)

        observation, _, _, _, _ = env.step(
            Action.MOVE_UP
        )

        assert env.observation_space.contains(
            observation
        )

        env.close()

    def test_ghost_against_scripted_runner(self):
        env = GhostChaseSingleAgentEnv(
            learner_id="ghost_0",
            runner_count=1,
            include_ghost=True,
            opponents={
                "runner_0": ScriptedRunnerController(
                    CONFIG
                ),
            },
        )

        env.reset(seed=42)

        observation, _, _, _, _ = env.step(
            Action.STAY
        )

        assert env.observation_space.contains(
            observation
        )

        env.close()

    def test_opponents_decide_once_per_transition(self):
        controller = CountingController()

        env = GhostChaseSingleAgentEnv(
            include_ghost=True,
            opponents={
                "ghost_0": controller,
            },
        )

        env.reset(seed=42)

        env.step(Action.STAY)

        assert controller.calls == 1

        assert env.simulation.state.tick == TICKS

        env.step(Action.STAY)

        assert controller.calls == 2

        env.close()

    def test_single_agent_truncation(self):
        env = GhostChaseSingleAgentEnv(
            max_decisions=1,
        )

        env.reset(seed=42)

        _, _, term, trunc, info = env.step(
            Action.STAY
        )

        assert not term
        assert trunc

        assert info[
            "termination_reason"
        ] == "decision_limit"

        with pytest.raises(RuntimeError):
            env.step(Action.STAY)

        env.close()

    def test_step_before_reset(self):
        env = GhostChaseSingleAgentEnv()

        with pytest.raises(RuntimeError):
            env.step(Action.STAY)


# ============================================================
# Official API compliance tests
# ============================================================


@pytest.mark.parametrize(
    ("runner_count", "include_ghost"),
    [
        (1, False),
        (1, True),
        (2, True),
    ],
)
def test_pettingzoo_parallel_api(
    runner_count,
    include_ghost,
):
    env = GhostChaseParallelEnv(
        short_config(),
        runner_count=runner_count,
        include_ghost=include_ghost,
    )

    try:
        parallel_api_test(
            env,
            num_cycles=100,
        )

    finally:
        env.close()


@pytest.mark.parametrize("ghost_learner", [False, True])
def test_gymnasium_api(ghost_learner):
    config = short_config()
    env = GhostChaseSingleAgentEnv(
        config, learner_id="ghost_0" if ghost_learner else "runner_0",
        runner_count=2 if ghost_learner else 1, include_ghost=ghost_learner,
        opponents={f"runner_{i}": ScriptedRunnerController(config) for i in range(2)}
        if ghost_learner else {},
    )

    try:
        check_env(
            env,
            skip_render_check=True,
        )

    finally:
        env.close()
        