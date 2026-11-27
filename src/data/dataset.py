"""MNIST transforms, reproducible validation split, and data loading."""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.data.statistics import label_counts


def load_mnist(root, *, download=True, normalize=True, mean=0.1307, std=0.3081):
    steps = [transforms.ToTensor()]
    if normalize:
        steps.append(transforms.Normalize((mean,), (std,)))
    transform = transforms.Compose(steps)
    return (
        datasets.MNIST(root, train=True, transform=transform, download=download),
        datasets.MNIST(root, train=False, transform=transform, download=download),
    )


def split_dataset(dataset, validation_ratio, seed):
    if not 0 < validation_ratio < 1:
        raise ValueError("Validation ratio must be in (0, 1)")
    validation_size = int(len(dataset) * validation_ratio)
    if not 0 < validation_size < len(dataset):
        raise ValueError("Split must leave at least one sample in each subset")
    sizes = [len(dataset) - validation_size, validation_size]
    return random_split(dataset, sizes, generator=torch.Generator().manual_seed(seed))


def create_dataloader(dataset, batch_size, *, shuffle=False, num_workers=0, seed=42):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )


def inspect_dataset(dataset):
    if not len(dataset):
        raise ValueError("Dataset is empty")
    image, _ = dataset[0]
    return {
        "samples": len(dataset),
        "image_shape": list(image.shape),
        "label_counts": label_counts(dataset),
    }
