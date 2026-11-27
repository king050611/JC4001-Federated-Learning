"""Load and validate project defaults, experiment settings, and CLI overrides."""

from collections.abc import Mapping
from copy import deepcopy
import math
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def _read_yaml(path):
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read configuration {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return config


def _overlay(config, overrides, prefix=""):
    for key, value in overrides.items():
        field = f"{prefix}{key}"
        if key not in config:
            raise ValueError(f"Unknown configuration key: {field}")
        original = config[key]
        if isinstance(original, dict):
            if not isinstance(value, Mapping):
                raise ValueError(f"{field} must be a mapping")
            _overlay(original, value, f"{field}.")
        else:
            config[key] = deepcopy(value)


def project_path(value):
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve()


def _require(condition, field, expectation):
    if not condition:
        raise ValueError(f"{field} must be {expectation}")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_config(config):
    project = config["project"]
    data = config["data"]
    model = config["model"]
    training = config["training"]
    federated = config["federated"]
    partition = config["partition"]
    evaluation = config["evaluation"]
    output = config["output"]

    for field, value in {
        "training.batch_size": training["batch_size"],
        "training.centralized_epochs": training["centralized_epochs"],
        "federated.num_clients": federated["num_clients"],
        "federated.local_epochs": federated["local_epochs"],
        "federated.communication_rounds": federated["communication_rounds"],
        "partition.shards_per_client": partition["shards_per_client"],
        "evaluation.evaluate_every": evaluation["evaluate_every"],
    }.items():
        _require(type(value) is int and value > 0, field, "a positive integer")

    for field, value in {
        "training.learning_rate": training["learning_rate"],
        "data.normalization_std": data["normalization_std"],
    }.items():
        _require(_number(value) and value > 0, field, "positive and finite")

    for field, value, allowed in [
        ("project.device", project["device"], ("auto", "cpu", "cuda")),
        ("data.name", data["name"], ("MNIST",)),
        ("model.name", model["name"], ("mlp",)),
        ("model.input_size", model["input_size"], (784,)),
        ("model.num_classes", model["num_classes"], (10,)),
        ("training.optimizer", training["optimizer"], ("sgd",)),
        ("federated.aggregation", federated["aggregation"], ("fedavg",)),
        ("partition.type", partition["type"], ("iid", "non-iid")),
    ]:
        _require(any(type(value) is type(option) and value == option for option in allowed),
                 field, "one of " + ", ".join(map(str, allowed)))

    seed = project["seed"]
    _require(type(seed) is int and 0 <= seed < 2**32, "project.seed", "a 32-bit unsigned integer")
    name = project["name"]
    _require(isinstance(name, str) and bool(name.strip()), "project.name", "a nonempty string")
    workers = data["num_workers"]
    _require(type(workers) is int and workers >= 0, "data.num_workers", "a nonnegative integer")
    ratio = data["validation_ratio"]
    _require(_number(ratio) and 0 < ratio < 1, "data.validation_ratio", "in (0, 1)")
    _require(_number(data["normalization_mean"]), "data.normalization_mean", "finite")
    hidden = model["hidden_sizes"]
    _require(isinstance(hidden, list) and bool(hidden)
             and all(type(size) is int and size > 0 for size in hidden),
             "model.hidden_sizes", "a nonempty list of positive integers")
    momentum = training["momentum"]
    _require(_number(momentum) and 0 <= momentum < 1, "training.momentum", "in [0, 1)")
    fraction = federated["client_fraction"]
    _require(_number(fraction) and 0 < fraction <= 1, "federated.client_fraction", "in (0, 1]")
    target = evaluation["target_accuracy"]
    _require(_number(target) and 0 < target <= 1, "evaluation.target_accuracy", "in (0, 1]")

    for section, fields in (("data", ("download", "normalize")),
                            ("output", ("save_metrics", "save_checkpoint", "save_config", "save_logs"))):
        for field in fields:
            _require(type(config[section][field]) is bool, f"{section}.{field}", "a boolean")

    for section in ("data", "output"):
        value = config[section]["root"]
        field = f"{section}.root"
        _require(isinstance(value, str) and bool(value.strip()) and "\x00" not in value,
                 field, "a valid nonempty directory path")
        try:
            path = project_path(value)
            for parent in (path, *path.parents):
                _require(not parent.exists() or parent.is_dir(), field, "a directory path")
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Invalid {field}: {value}") from exc


def load_config(experiment_path=None, overrides=None):
    config = _read_yaml(DEFAULT_CONFIG)
    if experiment_path is not None:
        _overlay(config, _read_yaml(Path(experiment_path)))
    if overrides is not None:
        _overlay(config, overrides)
    validate_config(config)
    return config
