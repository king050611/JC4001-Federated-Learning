from typing import Protocol

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.evaluation.metrics import EvaluationResult
from src.federated.types import ClientUpdate, ModelState


class FederatedClient(Protocol):
    """Contract for a logical client. TODO: implement in Step 4."""

    client_id: int
    local_dataset: Dataset
    local_dataloader: DataLoader
    local_model: nn.Module
    num_samples: int
    device: torch.device
    config: dict

    def receive_global_model(self, model_state: ModelState) -> None:
        """Copy the round's global parameters into the independent local model."""
        ...

    def train_local_model(self, round_id: int) -> ClientUpdate:
        """Train on local data with a new optimizer and snapshot the resulting state."""
        ...

    def get_model_parameters(self) -> ModelState:
        """Return an independent snapshot of the local parameters."""
        ...

    def get_num_samples(self) -> int:
        ...

    def evaluate_local_model(self, loader: DataLoader) -> EvaluationResult:
        ...
