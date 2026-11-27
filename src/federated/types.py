from collections.abc import Mapping
from dataclasses import dataclass

from torch import Tensor

ModelState = Mapping[str, Tensor]


@dataclass(frozen=True)
class ClientUpdate:
    """Client-local metrics and a detached copy of the model state."""

    client_id: int
    round_id: int
    model_state: ModelState
    num_samples: int
    train_loss: float
    train_accuracy: float
    training_time: float


@dataclass(frozen=True)
class RoundResult:
    """Local training metrics and global validation metrics for one round."""

    round_id: int
    participating_clients: tuple[int, ...]
    total_samples: int
    train_loss: float
    train_accuracy: float
    validation_loss: float
    validation_accuracy: float
    round_time: float
