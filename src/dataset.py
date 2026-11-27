"""MNIST loading, normalization, and a reproducible validation split."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def load_mnist(root: Path, *, download: bool = True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    return (
        datasets.MNIST(root, train=True, transform=transform, download=download),
        datasets.MNIST(root, train=False, transform=transform, download=download),
    )


def split_train_validation(dataset, validation_ratio: float, seed: int):
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be in (0, 1)")
    validation_size = int(len(dataset) * validation_ratio)
    if not 0 < validation_size < len(dataset):
        raise ValueError("Split must leave at least one sample in each subset")
    sizes = (len(dataset) - validation_size, validation_size)
    return random_split(dataset, sizes, generator=torch.Generator().manual_seed(seed))


def create_dataloader(dataset, batch_size: int, *, shuffle: bool = False, seed: int = 42):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
    )


def _targets(dataset):
    if isinstance(dataset, Subset):
        indices = torch.as_tensor(dataset.indices, dtype=torch.long)
        return _targets(dataset.dataset)[indices]
    return torch.as_tensor(dataset.targets, dtype=torch.long)


def inspect_dataset(dataset):
    if not len(dataset):
        raise ValueError("Cannot inspect an empty dataset")
    image, _ = dataset[0]
    labels = _targets(dataset)
    if labels.shape != (len(dataset),) or ((labels < 0) | (labels > 9)).any():
        raise ValueError("Expected one digit label in [0, 9] for each sample")
    return {
        "samples": len(dataset),
        "image_shape": list(image.shape),
        "label_counts": torch.bincount(labels, minlength=10).tolist(),
    }
