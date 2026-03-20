from __future__ import annotations

from torch import nn

from core.config.base import DataConfig, ModelConfig
from core.models.mlp_sequence import SequenceMLP


def build_model(config: ModelConfig, data_config: DataConfig | None = None) -> nn.Module:
    input_dim = config.input_dim if config.input_dim is not None else data_config.input_dim
    output_dim = config.output_dim if config.output_dim is not None else data_config.input_dim

    if config.name == "mlp_sequence":
        return SequenceMLP(
            input_dim=input_dim,
            hidden_dim=config.hidden_dim,
            output_dim=output_dim,
        )

    raise ValueError(f"Unknown model: {config.name}")
