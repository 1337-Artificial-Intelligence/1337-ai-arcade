"""Fixed-capacity, uniformly sampled ring buffer on CPU."""
from __future__ import annotations

import copy
import math
import operator
from dataclasses import dataclass

import numpy as np
import torch


def validate_action(action: int, action_size: int) -> int:
    if isinstance(action, (bool, np.bool_)):
        raise ValueError('Boolean actions are invalid.')
    try:
        value = operator.index(action)
    except TypeError as exc:
        raise ValueError('Action must be an integer.') from exc
    if not 0 <= value < action_size:
        raise ValueError('Action is out of range.')
    return value


def observation_array(observation, size: int) -> np.ndarray:
    array = np.asarray(observation, dtype=np.float32)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f'Expected finite observation of shape ({size},).')
    return array


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity: int, observation_size: int, action_size: int = 3,
                 *, seed: int | None = None) -> None:
        if any(type(n) is not int or n <= 0 for n in (capacity, observation_size, action_size)):
            raise ValueError('Replay dimensions must be positive integers.')
        self.capacity = capacity
        self.observation_size = observation_size
        self.action_size = action_size
        self._rng = np.random.default_rng(seed)
        self._size = 0
        self._cursor = 0
        self._arrays = {
            'observations': np.empty((capacity, observation_size), dtype=np.float32),
            'next_observations': np.empty((capacity, observation_size), dtype=np.float32),
            'actions': np.empty(capacity, dtype=np.int64),
            'rewards': np.empty(capacity, dtype=np.float32),
            'terminated': np.empty(capacity, dtype=np.bool_),
            'truncated': np.empty(capacity, dtype=np.bool_),
        }

    def __len__(self) -> int:
        return self._size

    def clear(self) -> None:
        self._size = self._cursor = 0

    def add(self, observation, action: int, reward: float, next_observation,
            terminated: bool, truncated: bool = False) -> None:
        obs = observation_array(observation, self.observation_size)
        next_obs = observation_array(next_observation, self.observation_size)
        action = validate_action(action, self.action_size)
        reward = float(reward)
        if not math.isfinite(reward) or abs(reward) > np.finfo(np.float32).max:
            raise ValueError('Reward must be representable as a finite float32.')
        if not isinstance(terminated, (bool, np.bool_)) or not isinstance(truncated, (bool, np.bool_)):
            raise ValueError('Termination flags must be boolean.')
        values = dict(observations=obs, actions=action, rewards=reward,
                      next_observations=next_obs, terminated=terminated, truncated=truncated)
        for key, value in values.items():
            self._arrays[key][self._cursor] = value
        self._cursor = (self._cursor + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: str | torch.device = 'cpu') -> ReplayBatch:
        if type(batch_size) is not int or not 0 < batch_size <= self._size:
            raise ValueError('Invalid replay sample size.')
        indices = self._rng.choice(self._size, size=batch_size, replace=False)
        return ReplayBatch(**{
            name: torch.from_numpy(values[indices]).to(device)
            for name, values in self._arrays.items()
        })

    def state_dict(self) -> dict:
        # Only initialized entries are serialized; unused capacity is never read.
        return {
            'capacity': self.capacity, 'observation_size': self.observation_size,
            'action_size': self.action_size, 'size': self._size, 'cursor': self._cursor,
            'rng': copy.deepcopy(self._rng.bit_generator.state),
            'arrays': {k: torch.from_numpy(v[:self._size].copy()) for k, v in self._arrays.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        for key in ('capacity', 'observation_size', 'action_size'):
            if state[key] != getattr(self, key):
                raise ValueError(f'Incompatible replay {key}.')
        size, cursor = state['size'], state['cursor']
        if (type(size) is not int or type(cursor) is not int or not 0 <= size <= self.capacity
            or not 0 <= cursor < self.capacity or (size < self.capacity and cursor != size)):
            raise ValueError('Invalid replay counters.')
        if set(state['arrays']) != set(self._arrays):
            raise ValueError('Incompatible replay fields.')
        restored = {}
        for key, dest in self._arrays.items():
            source = state['arrays'][key].detach().cpu().numpy()
            if source.shape != dest[:size].shape or source.dtype != dest.dtype:
                raise ValueError(f'Invalid replay array: {key}.')
            if not np.isfinite(source).all():
                raise ValueError(f'Non-finite replay array: {key}.')
            restored[key] = source
        if np.any(restored['actions'] < 0) or np.any(restored['actions'] >= self.action_size):
            raise ValueError('Invalid replay actions.')
        rng = np.random.default_rng()
        rng.bit_generator.state = copy.deepcopy(state['rng'])
        for key, source in restored.items():
            self._arrays[key][:size] = source
        self._size, self._cursor, self._rng = size, cursor, rng
