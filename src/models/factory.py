from src.models.mlp import MNISTMLP


def build_model(config):
    if config["name"] != "mlp":
        raise ValueError(f"Unsupported model: {config['name']}")
    return MNISTMLP(config["input_size"], config["hidden_sizes"], config["num_classes"])


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())
