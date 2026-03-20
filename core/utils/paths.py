from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class RunPaths:
    experiment_dir: Path
    run_dir: Path
    checkpoints_dir: Path
    logs_dir: Path
    configs_dir: Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_run_paths(experiment_dir: Path, output_root: str, run_name: str) -> RunPaths:
    run_dir = experiment_dir / output_root / run_name
    paths = RunPaths(
        experiment_dir=experiment_dir,
        run_dir=run_dir,
        checkpoints_dir=run_dir / "checkpoints",
        logs_dir=run_dir / "logs",
        configs_dir=run_dir / "configs",
    )

    for path in (paths.run_dir, paths.checkpoints_dir, paths.logs_dir, paths.configs_dir):
        path.mkdir(parents=True, exist_ok=True)

    return paths
