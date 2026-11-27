from torch import nn


class MNISTMLP(nn.Module):
    """Fully connected network returning unnormalized class logits."""

    def __init__(self, input_size=784, hidden_sizes=(200, 200), num_classes=10):
        super().__init__()
        layers = [nn.Flatten()]
        widths = [input_size, *hidden_sizes]
        for in_features, out_features in zip(widths, widths[1:]):
            layers.extend([nn.Linear(in_features, out_features), nn.ReLU()])
        layers.append(nn.Linear(widths[-1], num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, images):
        return self.layers(images)
