from __future__ import annotations

import torch
from torch import nn


class SequenceMLP(nn.Module):
    """A tiny per-step MLP for sequence-shaped tensors."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, steps, dims = inputs.shape
        flat = inputs.reshape(batch_size * steps, dims)
        outputs = self.network(flat)
        return outputs.reshape(batch_size, steps, -1)
