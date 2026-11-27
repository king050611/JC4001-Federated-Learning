from collections.abc import Sequence

from torch.utils.data import DataLoader, Dataset

from src.data.partition import ClientPartitions
from src.federated.client import FederatedClient
from src.federated.server import FederatedServer
from src.federated.types import RoundResult


def initialize_clients(
    train_dataset: Dataset, partitions: ClientPartitions, config: dict,
) -> list[FederatedClient]:
    raise NotImplementedError("TODO: build independent logical clients from training indices")


def run_round(
    server: FederatedServer, clients: Sequence[FederatedClient], validation_loader: DataLoader,
) -> RoundResult:
    raise NotImplementedError("TODO: select, broadcast, train, aggregate, and validate")


def run_federated_training(config: dict) -> list[RoundResult]:
    raise NotImplementedError("TODO: manage communication rounds and perform final test evaluation")
