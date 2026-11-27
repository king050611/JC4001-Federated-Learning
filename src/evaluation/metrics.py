from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingMetrics:
    """Metrics for one epoch. Loss and accuracy are aggregated by sample."""

    loss: float
    accuracy: float
    num_samples: int


@dataclass(frozen=True)
class EvaluationResult:
    """Sample-weighted loss, fractional accuracy, and elapsed seconds."""

    accuracy: float
    loss: float
    num_samples: int
    evaluation_time: float
