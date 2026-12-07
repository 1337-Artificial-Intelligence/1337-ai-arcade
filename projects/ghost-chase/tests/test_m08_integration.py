"""Integration tests to run in the actual M07.2 Ghost Chase repository."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.agents import DQNSettings, GhostAgent, RunnerAgent
from src.config import DEFAULT_CONFIG
from src.environment.multi_agent_wrapper import GhostChaseParallelEnv, GhostChaseSingleAgentEnv
from src.environment.observations import OBSERVATION_SIZE, OBSERVATION_VERSION


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('learner_cls,learner_id,opponent_cls,opponent_id', [
    (RunnerAgent, 'runner_0', GhostAgent, 'ghost_0'),
    (GhostAgent, 'ghost_0', RunnerAgent, 'runner_0'),
])
def test_single_agent_against_frozen_policy(learner_cls, learner_id, opponent_cls, opponent_id):
    config = DEFAULT_CONFIG
    settings = replace(DQNSettings.from_training_config(config.training),
                       batch_size=4, replay_capacity=64, warmup_steps=4, optimization_interval=1)
    agent = learner_cls(config=config, settings=settings, device='cpu')
    opponent = opponent_cls(config=config, settings=settings, device='cpu').freeze(config=config)
    env = GhostChaseSingleAgentEnv(config, learner_id=learner_id, runner_count=1, include_ghost=True,
                                   opponents={opponent_id: opponent}, max_decisions=8)
    try:
        observation, _ = env.reset(seed=42)
        assert observation.shape == (OBSERVATION_SIZE,)
        assert agent.observation_version == OBSERVATION_VERSION
        for _ in range(8):
            action = agent.select_action(observation)
            following, reward, terminated, truncated, _ = env.step(action)
            agent.observe(observation, action, reward, following, terminated, truncated)
            observation = following
            if terminated or truncated:
                break
        assert agent.decisions == len(agent.replay) == 8
        assert agent.updates == 5
        assert np.isfinite(agent.q_values(observation)).all()
    finally:
        env.close()


def test_independent_multi_agent_updates():
    config = DEFAULT_CONFIG
    settings = replace(DQNSettings.from_training_config(config.training), batch_size=4,
                       replay_capacity=32, warmup_steps=4, optimization_interval=1)
    env = GhostChaseParallelEnv(config, max_decisions=8)
    try:
        observations, _ = env.reset(seed=43)
        agents = {key: (GhostAgent if key == 'ghost_0' else RunnerAgent)(
            config=config, settings=settings, device='cpu', seed=42+i)
            for i, key in enumerate(env.possible_agents)}
        while env.agents:
            actions = {key: agents[key].select_action(observations[key]) for key in env.agents}
            following, rewards, terms, truncs, _ = env.step(actions)
            for key in actions:
                agents[key].observe(observations[key], actions[key], rewards[key], following[key], terms[key], truncs[key])
            observations = following
        assert all(a.decisions == 8 and a.updates == 5 for a in agents.values())
        assert len({id(a.replay) for a in agents.values()}) == len(agents)
    finally:
        env.close()
