from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from core.data.base import build_dataloader
from core.experiment import prepare_run
from core.logging import RunLogger
from core.models import build_model
from core.training import evaluate_model, save_checkpoint, train_one_epoch
from core.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a paper reproduction experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    context = prepare_run(args.config, mode="train")
    config = context.config
    set_seed(config.runtime.seed)

    train_loader = build_dataloader(config.data, split="train")
    val_loader = build_dataloader(config.data, split=config.eval.split)

    model = build_model(config.model, data_config=config.data).to(context.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )

    for epoch in range(1, config.train.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=context.device,
            log_every_steps=config.train.log_every_steps,
            logger=context.logger,
        )
        val_metrics = evaluate_model(model=model, dataloader=val_loader, device=context.device)

        summary = {
            "epoch": float(epoch),
            "train/loss": train_metrics["loss"],
            "val/loss": val_metrics["loss"],
        }
        context.logger.log_metrics(summary)

        if epoch % config.train.checkpoint_every_epochs == 0:
            save_checkpoint(
                path=context.paths.checkpoints_dir / f"epoch_{epoch:03d}.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=asdict(config),
                metrics=summary,
            )

    save_checkpoint(
        path=context.paths.checkpoints_dir / config.eval.checkpoint_name,
        model=model,
        optimizer=optimizer,
        epoch=config.train.epochs,
        config=asdict(config),
        metrics=summary,
    )
    context.logger.write_summary(context.paths.run_dir / "train_summary.json", summary)


if __name__ == "__main__":
    main()
