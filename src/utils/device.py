import torch


def resolve_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable. Select --device cpu or auto.")
        return torch.device("cuda")
    raise ValueError(f"Unknown device: {preference}")
