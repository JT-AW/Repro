from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core.data.base import build_dataloader
from core.experiment import prepare_run
from core.models import build_model
from core.training import evaluate_model, load_checkpoint
from core.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a paper reproduction experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    context = prepare_run(args.config, mode="eval")
    config = context.config
    set_seed(config.runtime.seed)

    dataloader = build_dataloader(config.data, split=config.eval.split)
    model = build_model(config.model, data_config=config.data).to(context.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.lr)

    checkpoint_path = context.paths.checkpoints_dir / config.eval.checkpoint_name
    load_checkpoint(checkpoint_path, model=model, optimizer=optimizer, map_location=context.device)

    metrics = evaluate_model(model=model, dataloader=dataloader, device=context.device)
    summary = {f"{config.eval.split}/loss": metrics["loss"]}
    context.logger.log_metrics(summary)
    context.logger.write_summary(context.paths.run_dir / "eval_summary.json", summary)


if __name__ == "__main__":
    main()
