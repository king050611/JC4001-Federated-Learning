"""Label counts for an MNIST dataset or a subset of it."""

import torch
from torch.utils.data import Subset


def _targets(dataset):
    if isinstance(dataset, Subset):
        indices = torch.as_tensor(dataset.indices, dtype=torch.long)
        return _targets(dataset.dataset)[indices]
    return torch.as_tensor(dataset.targets, dtype=torch.long)


def label_counts(dataset):
    labels = _targets(dataset)
    if labels.ndim != 1 or labels.numel() != len(dataset) or ((labels < 0) | (labels > 9)).any():
        raise ValueError("Expected one digit label in [0, 9] for each MNIST sample")
    return torch.bincount(labels, minlength=10).tolist()
