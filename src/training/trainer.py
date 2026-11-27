"""Shared training interfaces for the centralized baseline and local clients."""

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.evaluation.metrics import TrainingMetrics


def build_optimizer(model: nn.Module, config: dict) -> Optimizer:
    raise NotImplementedError("TODO: construct the configured optimizer")


def train_one_epoch(
    model: nn.Module, loader: DataLoader, optimizer: Optimizer, device: torch.device,
) -> TrainingMetrics:
    raise NotImplementedError("TODO: implement one epoch of model training")


def train_epochs(
    model: nn.Module, loader: DataLoader, optimizer: Optimizer, device: torch.device, epochs: int,
) -> list[TrainingMetrics]:
    raise NotImplementedError("TODO: reuse train_one_epoch and return per-epoch metrics")
