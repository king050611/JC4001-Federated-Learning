import pytest
import torch
from torch.utils.data import Dataset

from src.data.dataset import create_dataloader, inspect_dataset, split_dataset


class DigitFixtures(Dataset):
    """Small in-memory fixture for split and loader unit tests."""

    targets = torch.arange(30) % 10

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return torch.zeros(1, 28, 28), self.targets[index]


def test_split_is_reproducible_disjoint_and_complete():
    data = DigitFixtures()
    train, validation = split_dataset(data, 0.2, 42)
    assert (len(train), len(validation)) == (24, 6)
    assert train.indices == split_dataset(data, 0.2, 42)[0].indices
    assert train.indices != split_dataset(data, 0.2, 43)[0].indices
    assert set(train.indices).isdisjoint(validation.indices)
    assert set(train.indices) | set(validation.indices) == set(range(len(data)))


def test_inspection_and_batch_output():
    training, _ = split_dataset(DigitFixtures(), 0.2, 42)
    details = inspect_dataset(training)
    assert details["image_shape"] == [1, 28, 28]
    assert details["label_counts"] == torch.bincount(
        training.dataset.targets[training.indices], minlength=10
    ).tolist()
    images, labels = next(iter(create_dataloader(training, 7)))
    assert images.shape == (7, 1, 28, 28)
    assert labels.shape == (7,)
    assert labels.dtype == torch.long


def test_split_rejects_empty_validation_subset():
    with pytest.raises(ValueError, match="at least one sample"):
        split_dataset(DigitFixtures(), 0.01, 42)
