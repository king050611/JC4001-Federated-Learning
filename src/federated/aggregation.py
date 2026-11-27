from collections.abc import Sequence

from src.federated.types import ClientUpdate, ModelState


def fedavg(client_updates: Sequence[ClientUpdate]) -> ModelState:
    """Return an independent state weighted by each client's local sample count."""
    raise NotImplementedError("TODO: validate compatible model states and implement FedAvg")
