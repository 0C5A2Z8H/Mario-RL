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

    def _timeout_features(self, pixels, dense_rows):
        """Keep rare CUDA timeouts sparse without changing dense reduction shapes.

        On the RTX 6000D, cuDNN switches TF32 kernels for a singleton and
        some wider batches. Split sparse work into groups of at most 16.
        A singleton uses the same image twice, never a different worker's
        observation. Only the small post-convolution maps need full width.
        """
        n = len(pixels)
        if n == 1:
            pixels = pixels.expand(2, -1, -1, -1).contiguous()
        if n > 16:
            parts = pixels.chunk((n + 15) // 16)
            maps = torch.cat([self.convolutions(part) for part in parts])
        else:
            maps = self.convolutions(pixels)
        self._activations = maps[:n]
        padded = maps.new_zeros((dense_rows, *maps.shape[1:]))
        padded[:n] = self._activations
        return self.projection(padded)

    def forward_features(self, obs, *, dense_rows=None):
        dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else torch.float32
        )
        pixels = obs.to(dtype) / 255.0
        if dense_rows is not None:
            return self._timeout_features(pixels, dense_rows)
        self._activations = self.convolutions(pixels)
        return self.projection(self._activations)

    def get_last_conv_activations(self):
        return self._activations

    def forward(self, obs, *, dense_rows=None):
        return self.forward_features(obs, dense_rows=dense_rows)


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
