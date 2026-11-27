"""Future client partitions use indices relative to the training subset."""

from collections.abc import Sequence

ClientPartitions = dict[int, list[int]]


def partition_iid(num_samples: int, num_clients: int, seed: int) -> ClientPartitions:
    raise NotImplementedError("TODO: randomly allocate disjoint training indices")


def partition_non_iid(
    labels: Sequence[int], num_clients: int, shards_per_client: int, seed: int,
) -> ClientPartitions:
    raise NotImplementedError("TODO: allocate label-sorted shards")


def partition_dataset(labels: Sequence[int], config: dict, seed: int) -> ClientPartitions:
    raise NotImplementedError("TODO: select a partition strategy and validate its output")


def validate_partition(partitions: ClientPartitions, num_samples: int, num_clients: int) -> None:
    raise NotImplementedError("TODO: check client IDs, nonempty subsets, and exact index coverage")
