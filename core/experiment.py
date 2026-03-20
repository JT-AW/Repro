from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch

from core.config import ExperimentConfig, load_experiment_config
from core.logging import RunLogger
from core.utils import resolve_device
from core.utils.paths import RunPaths, build_run_paths


@dataclass(slots=True)
class RunContext:
    config: ExperimentConfig
    config_path: Path
    experiment_dir: Path
    paths: RunPaths
    device: torch.device
    logger: RunLogger


def prepare_run(config_path: Path, mode: str) -> RunContext:
    resolved_config_path = config_path.resolve()
    config = load_experiment_config(resolved_config_path)
    experiment_dir = resolved_config_path.parents[1]
    paths = build_run_paths(
        experiment_dir=experiment_dir,
        output_root=config.output_root,
        run_name=config.run_name,
    )
    device = resolve_device(config.runtime.device)
    logger = RunLogger(
        paths.logs_dir / f"{mode}_metrics.jsonl",
        console_prefix=f"[{config.experiment_name}:{config.run_name}]",
    )

    snapshot_path = paths.configs_dir / resolved_config_path.name
    if not snapshot_path.exists():
        shutil.copy2(resolved_config_path, snapshot_path)

    metadata = {
        "experiment_name": config.experiment_name,
        "run_name": config.run_name,
        "mode": mode,
        "device": str(device),
    }
    (paths.run_dir / "run_meta.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return RunContext(
        config=config,
        config_path=resolved_config_path,
        experiment_dir=experiment_dir,
        paths=paths,
        device=device,
        logger=logger,
    )
