from pathlib import Path

import pytest

from core.config import load_experiment_config


def test_load_template_config() -> None:
    config = load_experiment_config(
        Path("experiments/paper_001_template/configs/train.yaml")
    )

    assert config.experiment_name == "paper_001_template"
    assert config.run_name == "baseline"
    assert config.data.name == "dummy_sequence"
    assert config.model.name == "mlp_sequence"

def test_missing_required_section_raises(tmp_path: Path) -> None:
    bad_config = tmp_path / "bad_config.yaml"
    bad_config.write_text("experiment_name: broken\noutput_root: artifacts\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_experiment_config(bad_config)
