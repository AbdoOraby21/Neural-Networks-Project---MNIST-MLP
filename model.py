import torch
import torch.nn as nn


class MLP(nn.Module):
    """Three-layer perceptron for 28x28 grayscale digits."""

    def __init__(self, hidden=(256, 128), dropout=0.2, num_classes=10):
        super().__init__()
        layers = []
        prev = 28 * 28
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))
