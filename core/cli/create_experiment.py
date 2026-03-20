from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a new experiment from the template.")
    parser.add_argument("--name", required=True, help="Name of the new experiment directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    template_dir = repo_root / "experiments" / "paper_001_template"
    destination_dir = repo_root / "experiments" / args.name

    if destination_dir.exists():
        raise FileExistsError(f"Experiment already exists: {destination_dir}")

    shutil.copytree(template_dir, destination_dir)

    for path in destination_dir.rglob("*"):
        if not path.is_file():
            continue

        text = path.read_text(encoding="utf-8")
        updated = text.replace("paper_001_template", args.name)
        if updated != text:
            path.write_text(updated, encoding="utf-8")

    print(f"Created experiment at {destination_dir}")
