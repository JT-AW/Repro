from core.config import DataConfig
from core.data.base import build_dataloader


def test_dummy_dataset_shapes() -> None:
    config = DataConfig(
        name="dummy_sequence",
        batch_size=4,
        sequence_length=6,
        input_dim=3,
        train_size=12,
        val_size=8,
    )

    batch = next(iter(build_dataloader(config, split="train")))
    assert batch["inputs"].shape == (4, 6, 3)
    assert batch["targets"].shape == (4, 6, 3)
