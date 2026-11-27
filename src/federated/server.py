from collections.abc import Sequence
from typing import Protocol

from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import EvaluationResult
from src.federated.types import ClientUpdate, ModelState


class FederatedServer(Protocol):
    """Contract for the global model owner. TODO: implement in Step 5."""

    global_model: nn.Module
    current_round: int
    aggregation_method: str
    config: dict

    def get_global_parameters(self) -> ModelState:
        """Return an independent snapshot for broadcasting to clients."""
        ...

    def select_clients(self, client_ids: Sequence[int]) -> list[int]:
        ...

    def aggregate_updates(self, updates: Sequence[ClientUpdate]) -> ModelState:
        ...

    def update_global_model(self, model_state: ModelState) -> None:
        ...

    def evaluate_global_model(self, loader: DataLoader) -> EvaluationResult:
        ...
