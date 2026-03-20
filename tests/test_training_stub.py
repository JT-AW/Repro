from dataclasses import asdict
from pathlib import Path

import torch

from core.config import ExperimentConfig, DataConfig, ModelConfig
from core.data.base import build_dataloader
from core.experiment import prepare_run
from core.models import build_model
from core.training import evaluate_model, save_checkpoint, train_one_epoch


def test_training_step_and_checkpoint(tmp_path: Path) -> None:
    experiment_dir = tmp_path / "paper_smoke"
    config_dir = experiment_dir / "configs"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "train.yaml"
    config_path.write_text(
        "\n".join(
            [
                "experiment_name: smoke_test",
                "run_name: trial_a",
                "output_root: artifacts",
                "data:",
                "  name: dummy_sequence",
                "  batch_size: 4",
                "  sequence_length: 5",
                "  input_dim: 3",
                "  train_size: 16",
                "  val_size: 8",
                "model:",
                "  name: mlp_sequence",
                "  hidden_dim: 8",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    context = prepare_run(config_path, mode="train")
    config = ExperimentConfig(
        experiment_name="smoke_test",
        run_name="trial_a",
        output_root="artifacts",
        data=DataConfig(
            name="dummy_sequence",
            batch_size=4,
            sequence_length=5,
            input_dim=3,
            train_size=16,
            val_size=8,
        ),
        model=ModelConfig(
            name="mlp_sequence",
            hidden_dim=8,
        ),
    )

    model = build_model(config.model, data_config=config.data).to(context.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    train_loader = build_dataloader(config.data, split="train")
    val_loader = build_dataloader(config.data, split="val")

    train_metrics = train_one_epoch(
        model=model,
        dataloader=train_loader,
        optimizer=optimizer,
        device=context.device,
        log_every_steps=100,
    )
    val_metrics = evaluate_model(model=model, dataloader=val_loader, device=context.device)

    checkpoint_path = context.paths.checkpoints_dir / "last.pt"
    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=1,
        config=asdict(config),
        metrics={"train/loss": train_metrics["loss"], "val/loss": val_metrics["loss"]},
    )

    assert "loss" in train_metrics
    assert "loss" in val_metrics
    assert checkpoint_path.exists()
    assert (context.paths.configs_dir / "train.yaml").exists()
