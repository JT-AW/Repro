# World Model Reproduction Repo

Minimal PyTorch skeleton for paper reproductions in world models and adjacent sequence-modeling work. The repo keeps shared infrastructure small and explicit, while each paper lives in its own thin folder under `experiments/`.

## Repo Layout

```text
core/          Reusable config, data, model, training, logging, and utility code
experiments/   One folder per paper reproduction with its own entrypoints and configs
scripts/       Small workflow helpers
tests/         Lightweight regression tests for shared infrastructure
```

## Quick Start

Install dependencies with `uv`:

```bash
uv sync
```

Run the template training stub:

```bash
uv run python experiments/paper_001_template/train.py --config experiments/paper_001_template/configs/train.yaml
```

Run the template evaluation stub:

```bash
uv run python experiments/paper_001_template/eval.py --config experiments/paper_001_template/configs/eval.yaml
```

Create a new experiment from the template:

```bash
uv run repro-new-experiment --name paper_002_my_paper
```

Run tests:

```bash
uv run pytest
```

## Developer Note

Put code in `core/` only when it is generic enough to reuse across multiple reproductions. Good candidates are config loading, checkpointing, simple logging, common dataset wrappers, or training utilities that do not encode a specific paper's assumptions.

Put code in `experiments/` when it is specific to one paper, one evaluation protocol, one architecture variant, or one-off glue code. Start local to the experiment first, then extract to `core/` only after repetition appears.

## Design Choices

- PyTorch is the default framework.
- YAML plus dataclasses keeps configs typed without adding a larger framework.
- Each experiment owns its `train.py` and `eval.py` entrypoints.
- Run artifacts live under each experiment folder so work stays local and easy to inspect.
- Shared code is intentionally lightweight so new reproductions stay easy to inspect and debug.

## Template Workflow

Each experiment config defines:

- `experiment_name`: stable identifier for the paper reproduction
- `run_name`: short label for the specific run or ablation
- `output_root`: parent folder inside the experiment, usually `artifacts`

The actual run directory is derived automatically as:

```text
experiments/<paper_name>/<output_root>/<run_name>/
```

This keeps config files portable and avoids hard-coding fragile relative paths.

## What This Skeleton Is Good For

- Bootstrapping new paper reproductions quickly.
- Keeping reproducibility basics in place from the start.
- Reusing only the plumbing that is likely to pay off across many experiments.

## What This Skeleton Does Not Solve Yet

- Distributed training and cluster orchestration.
- Large model registries or generic trainer frameworks.
- Rich experiment tracking backends.
- Dataset versioning and heavy data pipelines.

## Next 5 High-Leverage Improvements After The First 2 Reproductions

1. Add a tiny registry layer only for datasets or models that are reused by more than one experiment.
2. Add CLI config overrides for quick ablations without adopting a heavier config system.
3. Standardize artifact summaries so results across experiments are easier to compare.
4. Extract any repeated world-model building blocks that show up in both reproductions.
5. Add a small benchmark script that runs smoke tests across all experiment folders.
