"""Fully connected Q-network; construction defaults to CPU."""
from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, observation_size: int, action_size: int = 3,
                 hidden_layers: tuple[int, ...] = (128, 128)) -> None:
        super().__init__()
        dims = (observation_size, *hidden_layers, action_size)
        if not hidden_layers or any(type(n) is not int or n <= 0 for n in dims):
            raise ValueError('Network dimensions must be positive integers.')
        self.observation_size = observation_size
        self.action_size = action_size
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(dims, dims[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim not in (1, 2) or observations.shape[-1] != self.observation_size:
            raise ValueError('Expected [features] or [batch, features].')
        return self.network(observations)
