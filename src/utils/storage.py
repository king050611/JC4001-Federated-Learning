import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import torch
import yaml


def create_run_directory(root: Path, mode: str, seed: int) -> Path:
    development = root / "development"
    development.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(tempfile.mkdtemp(prefix=f"{mode}_{timestamp}_seed{seed}_", dir=development))


def save_config(path, config):
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_metrics(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, model):
    torch.save({"model_state": model.state_dict()}, path)


def load_checkpoint(path, model):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
