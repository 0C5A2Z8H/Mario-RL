"""Visual encoders for stacked 84×84 observations on the native 0–255 scale."""

import math

import torch
from torch import nn

RELU_GAIN = math.sqrt(2)


def orthogonal(layer, gain=RELU_GAIN):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class VisualEncoder(nn.Module):
    """The cached spatial feature map participates in the current forward graph."""

    def forward_features(self, obs):
        dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else torch.float32
        )
        self._activations = self.convolutions(obs.to(dtype) / 255.0)
        return self.projection(self._activations)

    def get_last_conv_activations(self):
        return self._activations

    def forward(self, obs):
        return self.forward_features(obs)


class NatureCNN(VisualEncoder):
    def __init__(self):
        super().__init__()
        self.convolutions = nn.Sequential(
            orthogonal(nn.Conv2d(4, 32, 8, stride=4)),
            nn.ReLU(),
            orthogonal(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            orthogonal(nn.Conv2d(64, 64, 3)),
            nn.ReLU(),
        )
        self.projection = nn.Sequential(
            nn.Flatten(), orthogonal(nn.Linear(3136, 512)), nn.ReLU()
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.branch(x)


class ImpalaResNet(VisualEncoder):
    def __init__(self, channels=(16, 32, 32)):
        super().__init__()
        stages = []
        in_channels = 4
        for out_channels in channels:
            stages.extend(
                [
                    nn.Conv2d(in_channels, out_channels, 3, padding=1),
                    nn.MaxPool2d(3, stride=2, padding=1),
                    ResidualBlock(out_channels),
                    ResidualBlock(out_channels),
                ]
            )
            in_channels = out_channels
        self.convolutions = nn.Sequential(*stages)
        self.projection = nn.Sequential(
            nn.ReLU(), nn.Flatten(), nn.Linear(11 * 11 * in_channels, 512), nn.ReLU()
        )


def build_encoder(backbone):
    if isinstance(backbone, nn.Module):
        return backbone
    encoders = {
        "nature": NatureCNN,
        "naturecnn": NatureCNN,
        "impala": ImpalaResNet,
        "impalaresnet": ImpalaResNet,
    }
    return encoders[backbone.lower().replace("-", "").replace("_", "")]()
