from dataclasses import dataclass, field


@dataclass(slots=True)
class RuntimeConfig:
    device: str = "auto"
    seed: int = 7
    dtype: str = "float32"


@dataclass(slots=True)
class DataConfig:
    name: str
    data_root: str = "data"
    batch_size: int = 32
    num_workers: int = 0
    sequence_length: int = 16
    input_dim: int = 8
    train_size: int = 512
    val_size: int = 128


@dataclass(slots=True)
class ModelConfig:
    name: str
    input_dim: int | None = None
    hidden_dim: int = 64
    output_dim: int | None = None


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 0.0
    log_every_steps: int = 10
    checkpoint_every_epochs: int = 1


@dataclass(slots=True)
class EvalConfig:
    split: str = "val"
    checkpoint_name: str = "last.pt"


@dataclass(slots=True)
class ExperimentConfig:
    experiment_name: str
    run_name: str = "default"
    output_root: str = "artifacts"
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    data: DataConfig = field(default_factory=lambda: DataConfig(name="dummy_sequence"))
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            name="mlp_sequence",
            hidden_dim=64,
        )
    )
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
