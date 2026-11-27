import pytest

from src.utils.config import load_config


def test_cli_overrides_experiment_and_keeps_default_fields(tmp_path):
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text("training:\n  batch_size: 32\npartition:\n  type: non-iid\n", encoding="utf-8")
    config = load_config(experiment, {"training": {"batch_size": 8}})
    assert config["training"]["batch_size"] == 8
    assert config["training"]["learning_rate"] == 0.01
    assert config["partition"]["type"] == "non-iid"
    assert load_config()["training"]["batch_size"] == 64


@pytest.mark.parametrize(("section", "field", "value"), [
    ("training", "batch_size", True),
    ("training", "learning_rate", float("nan")),
    ("federated", "num_clients", 0),
    ("federated", "client_fraction", 1.01),
    ("federated", "communication_rounds", 0),
    ("federated", "local_epochs", 0),
    ("data", "validation_ratio", 1),
    ("partition", "type", "random"),
    ("output", "root", ""),
])
def test_rejects_invalid_config(section, field, value):
    with pytest.raises(ValueError, match=rf"{section}\.{field}"):
        load_config(overrides={section: {field: value}})


def test_rejects_unknown_key():
    with pytest.raises(ValueError, match="training.batchsize"):
        load_config(overrides={"training": {"batchsize": 32}})


def test_rejects_file_as_directory(tmp_path):
    path = tmp_path / "not_a_directory"
    path.touch()
    with pytest.raises(ValueError, match="data.root"):
        load_config(overrides={"data": {"root": str(path / "child")}})
