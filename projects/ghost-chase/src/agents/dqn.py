"""Independent (Double) DQN training and frozen inference policies."""
from __future__ import annotations

import copy
import math
import os
import pickle
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

from .model import QNetwork
from .replay_buffer import ReplayBuffer, ReplayBatch, observation_array, validate_action

CHECKPOINT_VERSION = 2
Role = Literal['runner', 'ghost']


def atomic_save(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class DQNSettings:
    hidden_layers: tuple[int, ...] = (128, 128)
    learning_rate: float = 0.0003
    gamma: float = 0.99
    batch_size: int = 128
    replay_capacity: int = 100_000
    warmup_steps: int = 5_000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay_steps: int = 100_000
    target_update_interval: int = 1_000
    optimization_interval: int = 4
    gradient_clip: float = 10.0
    double_dqn: bool = True

    @classmethod
    def from_training_config(cls, training) -> DQNSettings:
        return cls(**{f.name: getattr(training, f.name) for f in fields(cls)})

    def __post_init__(self) -> None:
        if not isinstance(self.hidden_layers, tuple) or not self.hidden_layers or any(
            type(n) is not int or n <= 0 for n in self.hidden_layers
        ):
            raise ValueError('hidden_layers must be a tuple of positive integers.')
        for name in ('batch_size', 'replay_capacity', 'epsilon_decay_steps',
                     'target_update_interval', 'optimization_interval'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer.')
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps <= self.replay_capacity:
            raise ValueError('Invalid replay warmup.')
        if self.batch_size > self.replay_capacity:
            raise ValueError('Batch size exceeds replay capacity.')
        for name in ('learning_rate', 'gradient_clip'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon_min <= self.epsilon_start <= 1:
            raise ValueError('Invalid gamma or epsilon range.')
        if type(self.double_dqn) is not bool:
            raise ValueError('double_dqn must be boolean.')


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    loss: float
    mean_q: float
    mean_target: float
    gradient_norm: float
    decisions: int
    updates: int
    distributions: dict | None = None


def resolve_device(preference: str | torch.device) -> torch.device:
    if str(preference) == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(preference)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and CUDA are supported.')
    if device.type == 'cuda' and (not torch.cuda.is_available() or
        (device.index is not None and device.index >= torch.cuda.device_count())):
        raise RuntimeError('Requested CUDA device is unavailable.')
    return device


def _build_model(size: int, actions: int, hidden: tuple[int, ...], seed: int) -> QNetwork:
    # Isolate CPU initialization from the caller's PyTorch RNG.
    # No CUDA state is seeded or initialized here.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return QNetwork(size, actions, hidden)


def _q_values(model: QNetwork, device: torch.device, observations) -> np.ndarray:
    array = np.asarray(observations, dtype=np.float32)
    if array.ndim not in (1, 2) or array.shape[-1] != model.observation_size or not np.isfinite(array).all():
        raise ValueError('Invalid observation or batch.')
    with torch.inference_mode():
        tensor = torch.as_tensor(array, device=device)
        return model(tensor).cpu().numpy()


def bellman_targets(online: QNetwork, target: QNetwork, batch: ReplayBatch,
                    gamma: float, double_dqn: bool = True, *, ceiling=None) -> torch.Tensor:
    """Bootstrap through external truncation, never through true termination."""
    with torch.no_grad():
        target_q = target(batch.next_observations)
        if double_dqn:
            greedy = online(batch.next_observations).argmax(dim=1, keepdim=True)
            next_q = target_q.gather(1, greedy).squeeze(1)
        else:
            next_q = target_q.max(dim=1).values
        values = batch.rewards + gamma * (~batch.terminated).float() * next_q
        return values if ceiling is None else values.clamp_max(ceiling)


def migrate_inputs(payload, role):
    """Append zero columns to the unchanged V4/V5 prefix. Only weights cross schemas."""
    from src.environment.observations import ESCAPE_OFFSET, GEOMETRY_OFFSET, OBSERVATION_SIZE, OBSERVATION_VERSION

    version = payload.get("observation_version")
    if version not in (4, 5):
        return payload
    if payload.get("role") != role:
        raise ValueError("Checkpoint role mismatch.")
    old_size = ESCAPE_OFFSET if version == 4 else GEOMETRY_OFFSET
    if payload.get("observation_size") != old_size or payload.get("action_size") != 3:
        raise ValueError("Invalid legacy observation_size or action_size.")
    source = payload["online"]
    key = "network.0.weight"
    first = source[key]
    if tuple(first.shape) != (payload["settings"]["hidden_layers"][0], old_size):
        raise ValueError("Invalid v4 input architecture.")
    expanded = first.new_zeros(first.shape[0], OBSERVATION_SIZE)
    expanded[:, :old_size] = first
    return {
        **{k: payload[k] for k in ("role", "checkpoint_version", "settings", "action_size")},
        "observation_size": OBSERVATION_SIZE, "observation_version": OBSERVATION_VERSION,
        "online": {**source, key: expanded},
        "provenance": {**payload.get("provenance", {}), "migration": f"v{version} to v{OBSERVATION_VERSION}, zero appended columns"},
    }


migrate_v4 = migrate_inputs  # Historical public function.


class FrozenPolicy:
    """Independent inference-only snapshot implementing Controller.select_action."""
    def __init__(self, model: QNetwork, *, role: Role, observation_version: int,
                 config=None, device: str | torch.device = 'cpu') -> None:
        self.role = role
        self.observation_version = observation_version
        self.config = config
        self.device = resolve_device(device)
        self.model = copy.deepcopy(model).to(self.device).eval()
        self.model.requires_grad_(False)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        role: Role,
        observation_size: int | None = None,
        observation_version: int | None = None,
        action_size: int = 3,
        config=None,
        device: str | torch.device = "cpu",
    ) -> FrozenPolicy:
        """Load an inference snapshot without constructing replay or an optimizer."""
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload.get("pipeline_version") == 1:
                if role not in payload["champions"]:
                    raise ValueError(f"No selected {role} at this checkpoint boundary.")
                payload = payload["champions"][role]
            return cls.from_state(
                payload.get("agent", payload),
                role=role,
                observation_size=observation_size,
                observation_version=observation_version,
                action_size=action_size,
                config=config,
                device=device,
            )
        except (
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            AttributeError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            raise ValueError(f"Invalid {role} checkpoint {path}: {exc}") from exc

    @classmethod
    def from_state(
        cls,
        payload,
        *,
        role,
        observation_size=None,
        observation_version=None,
        action_size=3,
        config=None,
        device="cpu",
    ):
        if observation_size is None or observation_version is None:
            from src.environment import observations as schema

            if observation_size is None:
                observation_size = schema.OBSERVATION_SIZE
            if observation_version is None:
                observation_version = schema.OBSERVATION_VERSION
        if observation_version == 6:
            payload = migrate_inputs(payload, role)
        expected = dict(
            checkpoint_version=CHECKPOINT_VERSION,
            role=role,
            observation_size=observation_size,
            observation_version=observation_version,
            action_size=action_size,
        )
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"Checkpoint {key} mismatch.")
        model = _build_model(
            observation_size,
            action_size,
            tuple(payload["settings"]["hidden_layers"]),
            0,
        )
        model.load_state_dict(payload["online"], strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Checkpoint contains nonfinite weights.")
        return cls(
            model,
            role=role,
            observation_version=observation_version,
            config=config,
            device=device,
        )

    def q_values(self, observations) -> np.ndarray:
        return _q_values(self.model, self.device, observations)

    def select_action(self, observation) -> int:
        if hasattr(observation, 'entity'):
            if observation.entity.entity_type.value != self.role:
                raise ValueError('Frozen controller role mismatch.')
            from src.environment import observations as schema
            if schema.OBSERVATION_VERSION != self.observation_version or schema.OBSERVATION_SIZE != self.model.observation_size:
                raise ValueError('Frozen policy observation schema mismatch.')
            from src.environment.entities import Action
            from src.config import DEFAULT_CONFIG
            encoded = schema.encode_observation(observation, self.config or DEFAULT_CONFIG)
            return Action(int(self.q_values(encoded).argmax()))
        array = observation_array(observation, self.model.observation_size)
        return int(self.q_values(array).argmax())


class DQNAgent:
    def __init__(self, *, role: Role, observation_size: int | None = None,
                 observation_version: int | None = None, action_size: int = 3,
                 settings: DQNSettings | None = None, config=None,
                 device: str | torch.device = 'auto', seed: int = 42) -> None:
        if role not in ('runner', 'ghost'):
            raise ValueError('Unknown agent role.')
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('Seed must be an unsigned 32-bit integer.')
        if observation_size is None or observation_version is None:
            from src.environment import observations as schema
            if observation_size is None:
                observation_size = schema.OBSERVATION_SIZE
            if observation_version is None:
                observation_version = schema.OBSERVATION_VERSION
        if type(observation_version) is not int or observation_version <= 0:
            raise ValueError('Invalid observation version.')
        if type(observation_size) is not int or observation_size <= 0 or type(action_size) is not int or action_size <= 0:
            raise ValueError('Invalid observation or action size.')
        if settings is None:
            if config is None:
                from src.config import DEFAULT_CONFIG
                config = DEFAULT_CONFIG
            settings = DQNSettings.from_training_config(config.training)
        self.settings = settings
        self.config = config
        self.role = role
        self.observation_size = observation_size
        self.observation_version = observation_version
        self.action_size = action_size
        self.device = resolve_device(device)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.online = _build_model(observation_size, action_size, settings.hidden_layers, seed).to(self.device)
        self.target = copy.deepcopy(self.online).eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=settings.learning_rate)
        self.loss_function = nn.SmoothL1Loss()
        self.replay = ReplayBuffer(settings.replay_capacity, observation_size, action_size, seed=seed + 1)
        self.decisions = 0
        self.return_ceiling = None
        self.diagnostic_interval = 0
        self.last_exploratory = False
        self.updates = 0
        self.target_syncs = 0
        self.exploration_origin = 0
        self.exploration_start = settings.epsilon_start

    @property
    def epsilon(self) -> float:
        s = self.settings
        elapsed = self.decisions - self.exploration_origin
        if elapsed >= s.epsilon_decay_steps:
            return s.epsilon_min
        progress = elapsed / s.epsilon_decay_steps
        return max(s.epsilon_min, self.exploration_start + (s.epsilon_min - self.exploration_start) * progress)

    def q_values(self, observations) -> np.ndarray:
        return _q_values(self.online, self.device, observations)

    def select_actions(self, observations, *, explore: bool = True) -> np.ndarray:
        array = np.asarray(observations, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != self.observation_size or not np.isfinite(array).all():
            raise ValueError('Expected finite [batch, features] observations.')
        count = array.shape[0]
        result = np.empty(count, dtype=np.int64)
        random_mask = self._rng.random(count) < self.epsilon if explore else np.zeros(count, dtype=bool)
        if count == 1:
            self.last_exploratory = bool(random_mask[0])
        if random_mask.any():
            result[random_mask] = self._rng.integers(self.action_size, size=int(random_mask.sum()))
        if (~random_mask).any():
            result[~random_mask] = self.q_values(array[~random_mask]).argmax(axis=1)
        return result

    def select_action(self, observation, *, explore: bool = True) -> int:
        array = observation_array(observation, self.observation_size)
        return int(self.select_actions(array[None, :], explore=explore)[0])

    def restart_exploration(self, start: float) -> None:
        if not self.settings.epsilon_min <= start <= 1:
            raise ValueError('Exploration restart must be between epsilon_min and 1.')
        self.exploration_origin = self.decisions
        self.exploration_start = start

    def sync_target(self) -> None:
        self.target_syncs += 1
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

    def optimize(self) -> OptimizationResult | None:
        s = self.settings
        if len(self.replay) < max(s.warmup_steps, s.batch_size):
            return None
        batch = self.replay.sample(s.batch_size, self.device)
        self.online.train()
        predictions = self.online(batch.observations)
        q = predictions.gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        expected = bellman_targets(self.online, self.target, batch, s.gamma, s.double_dqn, ceiling=self.return_ceiling)
        loss = self.loss_function(q, expected)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.online.parameters(), s.gradient_clip, error_if_nonfinite=True)
        details = None
        if self.diagnostic_interval and (self.updates + 1) % self.diagnostic_interval == 0:
            with torch.no_grad():
                values = predictions.detach()
                def stats(tensor):
                    x = tensor.cpu().numpy()
                    return dict(min=float(x.min()), mean=float(x.mean()), max=float(x.max()),
                                abs_max=float(np.abs(x).max()), p05=float(np.quantile(x,.05)),
                                median=float(np.median(x)), p95=float(np.quantile(x,.95)))
                details = dict(q=stats(q), all_q=stats(values), target=stats(expected),
                    td_error=stats(expected-q), replay_reward=stats(batch.rewards),
                    action_q={str(i): stats(values[:,i]) for i in range(self.action_size)},
                    disagreement=stats((values-self.target(batch.observations)).abs()),
                    parameter_norm=float(torch.linalg.vector_norm(torch.stack(
                        [p.norm() for p in self.online.parameters()]))),
                    learning_rate=self.optimizer.param_groups[0]["lr"], nonfinite=0)
        self.optimizer.step()
        self.updates += 1
        metrics = torch.stack((loss.detach(), q.detach().mean(), expected.mean(), norm.detach())).cpu().tolist()
        return OptimizationResult(*metrics, self.decisions, self.updates, details)

    def observe(self, observation, action: int, reward: float, next_observation,
                terminated: bool, truncated: bool = False) -> OptimizationResult | None:
        """Record one executed decision, schedule optimization and target sync."""
        self.replay.add(observation, action, reward, next_observation, terminated, truncated)
        self.decisions += 1
        result = None
        if self.decisions % self.settings.optimization_interval == 0:
            result = self.optimize()
        if self.decisions % self.settings.target_update_interval == 0:
            self.sync_target()
        return result

    def freeze(self, *, config=None, device: str | torch.device = 'cpu') -> FrozenPolicy:
        return FrozenPolicy(self.online, role=self.role, observation_version=self.observation_version,
                            config=config if config is not None else self.config, device=device)

    def _metadata(self) -> dict:
        return dict(checkpoint_version=CHECKPOINT_VERSION, role=self.role,
                    observation_size=self.observation_size, observation_version=self.observation_version,
                    action_size=self.action_size, settings=asdict(self.settings))

    def checkpoint_state(self, *, include_replay: bool = True) -> dict:
        payload = {**self._metadata(), 'online': self.online.state_dict()}
        if include_replay:
            payload.update(seed=self.seed, decisions=self.decisions, updates=self.updates,
                           target_syncs=self.target_syncs, exploration_origin=self.exploration_origin,
                           exploration_start=self.exploration_start,
                           target=self.target.state_dict(), optimizer=self.optimizer.state_dict(),
                           rng=copy.deepcopy(self._rng.bit_generator.state),
                           replay=self.replay.state_dict(), torch_rng=torch.get_rng_state(),
                           cuda_rng=(torch.cuda.get_rng_state(self.device)
                                     if self.device.type == 'cuda' else None))
        return payload

    def save_checkpoint(self, path: str | Path, *, include_replay: bool = True) -> None:
        """Atomically save a full agent or lightweight inference policy."""
        atomic_save(self.checkpoint_state(include_replay=include_replay), path)

    def load_checkpoint(self, path: str | Path, *, resume: bool = True) -> None:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        self.restore(payload, resume=resume)

    def restore(self, payload: dict, *, resume: bool = True) -> None:
        """Validate metadata and restore training state or start fresh from weights."""
        expected = self._metadata()
        if not resume and self.observation_version == 6:
            payload = migrate_inputs(payload, self.role)
        for key in ('checkpoint_version', 'role', 'observation_size', 'observation_version', 'action_size'):
            if payload.get(key) != expected[key]:
                raise ValueError(f'Checkpoint {key} mismatch.')
        if tuple(payload['settings']['hidden_layers']) != self.settings.hidden_layers:
            raise ValueError('Checkpoint architecture mismatch.')
        if resume and payload['settings'] != expected['settings']:
            raise ValueError('Checkpoint training settings mismatch.')
        if resume and payload.get('replay') is None:
            raise ValueError('Full resumption requires replay memory.')
        # Load into temporary objects so a rejected checkpoint leaves this agent intact.
        online = copy.deepcopy(self.online)
        online.load_state_dict(payload['online'], strict=True)
        if not all(torch.isfinite(p).all() for p in online.parameters()):
            raise ValueError("Checkpoint contains nonfinite online weights.")
        target = copy.deepcopy(online).eval()
        target.requires_grad_(False)
        optimizer = torch.optim.Adam(online.parameters(), lr=self.settings.learning_rate)
        replay = ReplayBuffer(self.settings.replay_capacity, self.observation_size, self.action_size, seed=self.seed + 1)
        rng = np.random.default_rng(self.seed)
        decisions = updates = syncs = origin = 0
        start = self.settings.epsilon_start
        seed = self.seed
        if resume:
            decisions, updates = payload['decisions'], payload['updates']
            seed = payload['seed']
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError('Invalid checkpoint seed.')
            if any(type(n) is not int or n < 0 for n in (decisions, updates)):
                raise ValueError('Invalid checkpoint counters.')
            syncs, origin, start = (payload['target_syncs'], payload['exploration_origin'],
                                    payload['exploration_start'])
            if (type(syncs) is not int or syncs < 0 or type(origin) is not int
                or not 0 <= origin <= decisions or not self.settings.epsilon_min <= start <= 1):
                raise ValueError('Invalid training schedule counters.')
            target.load_state_dict(payload['target'], strict=True)
            optimizer.load_state_dict(payload['optimizer'])
            replay.load_state_dict(payload['replay'])
            if len(replay) > decisions:
                raise ValueError('Replay size exceeds decision count.')
            rng.bit_generator.state = copy.deepcopy(payload['rng'])
            torch.set_rng_state(payload['torch_rng'])
            if self.device.type == 'cuda' and payload['cuda_rng'] is not None:
                torch.cuda.set_rng_state(payload['cuda_rng'], self.device)
        self.target_syncs, self.exploration_origin, self.exploration_start = syncs, origin, start
        self.online, self.target, self.optimizer, self.replay = online, target, optimizer, replay
        self._rng, self.decisions, self.updates, self.seed = rng, decisions, updates, seed
