import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import EvaluationResult


def evaluate(model: nn.Module, dataloader: DataLoader, device: torch.device) -> EvaluationResult:
    raise NotImplementedError("TODO: evaluate without gradients and weight batch losses by size")
