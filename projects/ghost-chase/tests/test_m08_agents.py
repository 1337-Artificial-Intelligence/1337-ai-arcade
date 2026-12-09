"""Standalone DQN tests; no gameplay or display dependencies required."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.agents import DQNSettings, GhostAgent, QNetwork, ReplayBatch, ReplayBuffer, RunnerAgent
from src.agents.dqn import bellman_targets
from src.environment.observations import OBSERVATION_SIZE


@pytest.fixture(scope='module', autouse=True)
def small_cpu_workload():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


SETTINGS = DQNSettings(hidden_layers=(16, 16), batch_size=4, replay_capacity=12,
                       warmup_steps=4, epsilon_decay_steps=8, optimization_interval=2,
                       target_update_interval=4)


def make(cls=RunnerAgent, **kwargs):
    defaults = dict(observation_size=5, observation_version=3, device='cpu', settings=SETTINGS, seed=42)
    defaults.update(kwargs)
    return cls(**defaults)


def obs(i=0):
    return np.full(5, i / 100, dtype=np.float32)


def advance(agent, i):
    action = agent.select_action(obs(i))
    result = agent.observe(obs(i), action, float(i % 3 - 1), obs(i + 1), i % 7 == 0, i % 11 == 0)
    return action, result


@pytest.mark.parametrize('batch', [None, 1, 8])
def test_model_shape(batch):
    model = QNetwork(OBSERVATION_SIZE)
    shape = (OBSERVATION_SIZE,) if batch is None else (batch, OBSERVATION_SIZE)
    expected = (3,) if batch is None else (batch, 3)
    assert model(torch.zeros(shape)).shape == expected
    assert sum(p.numel() for p in model.parameters()) == 28675


def test_model_invalid_shape():
    with pytest.raises(ValueError):
        QNetwork(5)(torch.zeros(6))


@pytest.mark.parametrize('kw', [dict(batch_size=0), dict(warmup_steps=-1), dict(gamma=1.1),
                               dict(epsilon_min=1.1), dict(hidden_layers=()), dict(learning_rate=float('nan'))])
def test_settings_validation(kw):
    with pytest.raises(ValueError):
        replace(SETTINGS, **kw)


def test_replay_ring_and_copy():
    buffer = ReplayBuffer(3, 5, seed=4)
    for i in range(5):
        value = obs(i)
        buffer.add(value, i % 3, i, obs(i+1), False)
        value[:] = 100
    batch = buffer.sample(3)
    assert len(buffer) == 3
    assert sorted(batch.rewards.tolist()) == [2, 3, 4]
    assert torch.allclose(batch.observations[:, 0] * 100, batch.rewards)
    assert batch.actions.dtype == torch.int64
    assert batch.terminated.dtype == torch.bool
    assert batch.observations.dtype == torch.float32
    assert batch.next_observations.shape == (3, 5)


@pytest.mark.parametrize('action', [True, np.bool_(True), -1, 3, 1.2, '1'])
def test_replay_invalid_action(action):
    buffer = ReplayBuffer(3, 5)
    with pytest.raises(ValueError):
        buffer.add(obs(), action, 1, obs(), False)
    assert len(buffer) == 0


@pytest.mark.parametrize('invalid', [np.zeros(4), np.full(5, np.nan), np.full(5, np.inf)])
def test_replay_invalid_observation(invalid):
    buffer = ReplayBuffer(3, 5)
    with pytest.raises(ValueError):
        buffer.add(invalid, 1, 1, obs(), False)
    assert len(buffer) == 0


def test_replay_empty_sample():
    with pytest.raises(ValueError):
        ReplayBuffer(3, 5).sample(1)


def test_replay_state_roundtrip():
    a, b = ReplayBuffer(3, 5, seed=1), ReplayBuffer(3, 5, seed=2)
    for i in range(5):
        a.add(obs(i), i % 3, i, obs(i+1), False, True)
    b.load_state_dict(a.state_dict())
    for _ in range(5):
        assert torch.equal(a.sample(2).rewards, b.sample(2).rewards)
    b.clear()
    assert len(b) == 0


@pytest.mark.parametrize('double,expected', [(True, 2.0), (False, 5.0)])
def test_bellman_targets(double, expected):
    online, target = QNetwork(5, hidden_layers=(4,)), QNetwork(5, hidden_layers=(4,))
    with torch.no_grad():
        for model, biases in [(online, [0., 10., 1.]), (target, [8., 2., 3.])]:
            for p in model.parameters():
                p.zero_()
            model.network[-1].bias.copy_(torch.tensor(biases))
    batch = ReplayBatch(torch.zeros(3, 5), torch.zeros(3, dtype=torch.long), torch.ones(3),
                        torch.zeros(3, 5), torch.tensor([False, True, False]), torch.tensor([False, False, True]))
    actual = bellman_targets(online, target, batch, .5, double)
    assert actual.tolist() == [expected, 1., expected]
    assert not actual.requires_grad


def test_epsilon_counts_executed_decisions():
    a = make()
    assert a.epsilon == 1.0
    for _ in range(10):
        a.select_action(obs())
    assert a.decisions == 0
    for i in range(4):
        advance(a, i)
    assert a.epsilon == pytest.approx(.525)
    for i in range(4, 15):
        advance(a, i)
    assert a.epsilon == pytest.approx(.05)


def test_optimization_schedule_and_target_sync():
    a = make()
    initial = [p.detach().clone() for p in a.online.parameters()]
    for i in range(3):
        assert advance(a, i)[1] is None
    result = advance(a, 3)[1]
    assert result is not None and result.loss >= 0 and np.isfinite(result.gradient_norm)
    assert a.updates == 1
    assert any(not torch.equal(p, q) for p, q in zip(initial, a.online.parameters()))
    assert all(torch.equal(p, q) for p, q in zip(a.online.parameters(), a.target.parameters()))
    for i in range(4, 6):
        advance(a, i)
    assert a.updates == 2
    assert any(not torch.equal(p, q) for p, q in zip(a.online.parameters(), a.target.parameters()))
    assert all(p.grad is None and not p.requires_grad for p in a.target.parameters())


def test_greedy_and_batch_inference():
    a = make()
    batch = np.stack([obs(i) for i in range(7)])
    actions = a.select_actions(batch, explore=False)
    assert actions.shape == (7,)
    assert np.array_equal(actions, a.q_values(batch).argmax(axis=1))
    assert [a.select_action(x, explore=False) for x in batch] == actions.tolist()


def test_greedy_does_not_consume_exploration_rng():
    a, b = make(), make()
    for _ in range(10):
        a.select_action(obs(), explore=False)
    assert [a.select_action(obs()) for _ in range(50)] == [b.select_action(obs()) for _ in range(50)]


def test_initialization_does_not_change_global_torch_rng():
    before = torch.random.get_rng_state().clone()
    make()
    assert torch.equal(before, torch.random.get_rng_state())


def test_seeded_agents_are_independent():
    a, b, c = make(), make(), make(GhostAgent, seed=43)
    assert np.array_equal(a.q_values(obs()), b.q_values(obs()))
    assert not np.array_equal(a.q_values(obs()), c.q_values(obs()))
    for i in range(6):
        assert advance(a, i) == advance(b, i)
    assert c.decisions == 0 and len(c.replay) == 0


def test_frozen_policy_independent_of_training():
    a = make()
    frozen = a.freeze()
    old = frozen.q_values(obs()).copy()
    for i in range(12):
        advance(a, i)
    assert np.array_equal(old, frozen.q_values(obs()))
    assert not any(p.requires_grad for p in frozen.model.parameters())
    assert frozen.select_action(obs()) == int(old.argmax())


def test_full_checkpoint_continuation(tmp_path):
    a = make()
    for i in range(17):
        advance(a, i)
    path = tmp_path / 'agent.pt'
    a.save_checkpoint(path)
    b = make(seed=999)
    b.load_checkpoint(path)
    assert (a.decisions, a.updates, a.epsilon, a.seed) == (b.decisions, b.updates, b.epsilon, b.seed)
    assert np.array_equal(a.q_values(obs()), b.q_values(obs()))
    for i in range(17, 37):
        assert advance(a, i) == advance(b, i)
    for x, y in zip(a.online.parameters(), b.online.parameters()):
        assert torch.equal(x, y)
    for x, y in zip(a.target.parameters(), b.target.parameters()):
        assert torch.equal(x, y)


def test_weights_only_checkpoint(tmp_path):
    a = make()
    for i in range(5):
        advance(a, i)
    path = tmp_path / 'weights.pt'
    a.save_checkpoint(path, include_replay=False)
    b = make()
    with pytest.raises(ValueError, match='replay'):
        b.load_checkpoint(path)
    b.load_checkpoint(path, resume=False)
    assert np.array_equal(a.q_values(obs()), b.q_values(obs()))
    assert b.decisions == b.updates == len(b.replay) == 0


@pytest.mark.parametrize('kwargs', [dict(observation_version=2), dict(observation_size=6), dict(action_size=4),
                                     dict(settings=replace(SETTINGS, hidden_layers=(8,)))])
def test_incompatible_checkpoint_rejected(tmp_path, kwargs):
    path = tmp_path / 'agent.pt'
    make().save_checkpoint(path)
    with pytest.raises(ValueError):
        make(**kwargs).load_checkpoint(path)


def test_role_mismatch(tmp_path):
    path = tmp_path / 'agent.pt'
    make().save_checkpoint(path)
    with pytest.raises(ValueError, match='role'):
        make(GhostAgent).load_checkpoint(path)


def test_settings_mismatch_only_for_resume(tmp_path):
    path = tmp_path / 'agent.pt'
    make().save_checkpoint(path)
    b = make(settings=replace(SETTINGS, gamma=.9))
    with pytest.raises(ValueError, match='settings'):
        b.load_checkpoint(path)
    b.load_checkpoint(path, resume=False)


def test_invalid_transition_not_counted():
    a = make()
    with pytest.raises(ValueError):
        a.observe(obs(), 3, 1., obs(), False)
    assert a.decisions == 0 and len(a.replay) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda_and_cpu_checkpoint(tmp_path):
    a = make(device='cuda')
    for i in range(6):
        advance(a, i)
    path = tmp_path / 'gpu.pt'
    a.save_checkpoint(path)
    b = make(device='cpu')
    b.load_checkpoint(path)
    np.testing.assert_allclose(a.q_values(obs()), b.q_values(obs()), rtol=1e-5, atol=1e-6)
    before_update = b.updates
    assert advance(b, 6)[0] in range(3)
    assert advance(b, 7)[1] is not None
    assert b.updates == before_update + 1


def test_frozen_checkpoint_inference(tmp_path):
    from src.agents import FrozenPolicy
    a = make()
    for i in range(8):
        advance(a, i)
    path = tmp_path / 'frozen.pt'
    a.save_checkpoint(path, include_replay=False)
    policy = FrozenPolicy.from_checkpoint(path, role='runner', observation_size=5, observation_version=3)
    assert np.array_equal(a.q_values(obs()), policy.q_values(obs()))
    assert not hasattr(policy, 'replay')
    with pytest.raises(ValueError, match='role'):
        FrozenPolicy.from_checkpoint(path, role='ghost', observation_size=5, observation_version=3)


def test_learns_simple_terminal_task():
    # Three one-hot observations; the matching discrete action pays +1.
    settings = replace(SETTINGS, hidden_layers=(16, 16), batch_size=16, replay_capacity=128,
                       warmup_steps=16, optimization_interval=1, learning_rate=.01,
                       epsilon_min=.1, epsilon_decay_steps=100)
    agent = make(observation_size=3, settings=settings)
    inputs = np.eye(3, dtype=np.float32)
    rng = np.random.default_rng(44)
    for _ in range(400):
        target = int(rng.integers(3))
        x = inputs[target]
        action = agent.select_action(x)
        agent.observe(x, action, 1. if target == action else -1., np.zeros(3, dtype=np.float32), True)
    assert agent.select_actions(inputs, explore=False).tolist() == [0, 1, 2]


def test_checkpoint_rng_and_lightweight_fields(tmp_path):
    a = make()
    a.restart_exploration(.4)
    path = tmp_path / 'rng.pt'
    original = torch.get_rng_state()
    try:
        a.save_checkpoint(path)
        draw = torch.rand(8)
        b = make()
        b.load_checkpoint(path)
        assert torch.equal(draw, torch.rand(8))
        assert b.epsilon == a.epsilon
        assert {'optimizer', 'target', 'replay', 'torch_rng'}.isdisjoint(
            a.checkpoint_state(include_replay=False))
    finally:
        torch.set_rng_state(original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cpu_to_cuda_continuation(tmp_path):
    a = make()
    for i in range(12):
        advance(a, i)
    path = tmp_path / 'cpu.pt'
    a.save_checkpoint(path)
    b = make(device='cuda')
    b.load_checkpoint(path)
    np.testing.assert_allclose(a.q_values(obs()), b.q_values(obs()), atol=1e-6)
    for i in range(12, 14):
        advance(b, i)
    assert b.updates == a.updates + 1
    b.save_checkpoint(path)
    expected = torch.rand(4, device='cuda')
    b.load_checkpoint(path)
    assert torch.equal(torch.rand(4, device='cuda'), expected)
