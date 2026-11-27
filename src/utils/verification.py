"""Step 1 checks shared by the command line and the smoke test."""

import torch
from torch import nn

from src.data.dataset import create_dataloader, inspect_dataset, load_mnist, split_dataset
from src.models.factory import build_model, count_parameters
from src.utils.config import project_path
from src.utils.storage import load_checkpoint, save_checkpoint


def check_dataset(config):
    data = config["data"]
    full_train, test = load_mnist(
        project_path(data["root"]),
        download=data["download"],
        normalize=data["normalize"],
        mean=data["normalization_mean"],
        std=data["normalization_std"],
    )
    if (len(full_train), len(test)) != (60_000, 10_000):
        raise ValueError("Expected 60,000 official training and 10,000 official test examples")

    seed = config["project"]["seed"]
    train, validation = split_dataset(full_train, data["validation_ratio"], seed)
    details = {
        "dataset": "MNIST",
        "original_training_samples": len(full_train),
        **{name: inspect_dataset(dataset)
           for name, dataset in (("train", train), ("validation", validation), ("test", test))},
    }
    if any(details[name]["image_shape"] != [1, 28, 28] for name in ("train", "validation", "test")):
        raise ValueError("Expected MNIST images shaped [1, 28, 28]")
    combined_counts = [sum(counts) for counts in zip(
        details["train"]["label_counts"], details["validation"]["label_counts"]
    )]
    if not all(combined_counts) or not all(details["test"]["label_counts"]):
        raise ValueError("Expected all ten MNIST classes in both official splits")
    details["num_classes"] = len(combined_counts)

    loader = create_dataloader(
        train, config["training"]["batch_size"], num_workers=data["num_workers"], seed=seed,
    )
    images, labels = next(iter(loader))
    expected_size = min(config["training"]["batch_size"], len(train))
    if (tuple(images.shape) != (expected_size, 1, 28, 28)
            or images.dtype != torch.float32 or not torch.isfinite(images).all()
            or tuple(labels.shape) != (expected_size,) or labels.dtype != torch.long
            or ((labels < 0) | (labels > 9)).any()):
        raise ValueError("DataLoader returned an invalid MNIST batch")
    details["batch_shape"] = list(images.shape)
    return details, (images, labels)


def check_model(config, device, batch=None):
    settings = config["model"]
    model = build_model(settings).to(device).eval()
    parameters = count_parameters(model)
    if settings["hidden_sizes"] == [200, 200] and parameters != 199_210:
        raise ValueError("Unexpected parameter count for MNIST 2NN")

    images, labels = batch if batch is not None else (torch.randn(4, 1, 28, 28), None)
    with torch.inference_mode():
        logits = model(images.to(device))
        if tuple(logits.shape) != (len(images), settings["num_classes"]) or not torch.isfinite(logits).all():
            raise ValueError("Model produced invalid logits")
        details = {
            "model": "MNIST MLP",
            "input_size": settings["input_size"],
            "hidden_sizes": settings["hidden_sizes"],
            "num_classes": settings["num_classes"],
            "total_parameters": parameters,
            "output_shape": list(logits.shape),
        }
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Cross-entropy loss is not finite")
            details["smoke_test_cross_entropy"] = loss.item()
    return details, model


def check_checkpoint(path, model, config):
    save_checkpoint(path, model)
    restored = build_model(config["model"])
    load_checkpoint(path, restored)
    restored_state = restored.state_dict()
    if any(not torch.equal(value.cpu(), restored_state[name])
           for name, value in model.state_dict().items()):
        raise ValueError("Checkpoint parameters changed during save and load")
