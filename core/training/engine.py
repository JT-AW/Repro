from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn


def _move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    log_every_steps: int = 10,
    logger: object | None = None,
) -> dict[str, float]:
    model.train()
    loss_fn = nn.MSELoss()
    running_loss = 0.0
    num_batches = 0

    for step, batch in enumerate(dataloader, start=1):
        batch = _move_batch_to_device(batch, device)
        predictions = model(batch["inputs"])
        loss = loss_fn(predictions, batch["targets"])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_value = float(loss.item())
        running_loss += loss_value
        num_batches += 1

        if logger is not None and step % log_every_steps == 0:
            logger.log_metrics({"train/loss": loss_value, "train/step": float(step)})

    average_loss = running_loss / max(num_batches, 1)
    return {"loss": average_loss}


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    loss_fn = nn.MSELoss()
    running_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        batch = _move_batch_to_device(batch, device)
        predictions = model(batch["inputs"])
        loss = loss_fn(predictions, batch["targets"])
        running_loss += float(loss.item())
        num_batches += 1

    return {"loss": running_loss / max(num_batches, 1)}
