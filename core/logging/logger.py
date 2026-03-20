from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class RunLogger:
    def __init__(self, log_path: Path, console_prefix: str = "") -> None:
        self.log_path = log_path
        self.console_prefix = console_prefix
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        line = json.dumps(metrics, sort_keys=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{line}\n")

        prefix = f"{self.console_prefix} " if self.console_prefix else ""
        print(f"{prefix}{line}")

    def write_summary(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
