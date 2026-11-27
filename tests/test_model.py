import torch

from src.utils.config import load_config
from src.utils.verification import check_checkpoint, check_model


def test_mnist_mlp_forward_loss_and_checkpoint(tmp_path):
    config = load_config()
    batch = torch.randn(8, 1, 28, 28), torch.arange(8, dtype=torch.long)
    details, model = check_model(config, torch.device("cpu"), batch)
    assert details["total_parameters"] == 199_210
    assert details["output_shape"] == [8, 10]
    assert details["smoke_test_cross_entropy"] > 0
    checkpoint = tmp_path / "model.pt"
    check_checkpoint(checkpoint, model, config)
    assert checkpoint.is_file()
