"""Random network distillation on the most recent grayscale successor frame."""

import torch
from torch import nn


def _network(predictor, features):
    layers = [
        nn.Conv2d(1, 32, 8, stride=4),
        nn.LeakyReLU(),
        nn.Conv2d(32, 64, 4, stride=2),
        nn.LeakyReLU(),
        nn.Conv2d(64, 64, 3),
        nn.LeakyReLU(),
        nn.Flatten(),
    ]
    width = 64 * 7 * 7
    if predictor:
        layers += [nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU()]
        width = 256
    return nn.Sequential(*layers, nn.Linear(width, features))


class RNDModule(nn.Module):
    """Fixed random target, learned predictor and checkpointed pixel moments."""

    def __init__(self, features=128):
        super().__init__()
        self.target = _network(False, features).requires_grad_(False)
        self.predictor = _network(True, features)
        self.register_buffer("obs_count", torch.tensor(1.0e-4, dtype=torch.float64))
        self.register_buffer("obs_mean", torch.zeros(1, 1, 84, 84))
        self.register_buffer("obs_var", torch.ones_like(self.obs_mean))

    @torch.no_grad()
    def update_observation_stats(self, next_obs):
        """Merge the new batch exactly once, never during PPO epochs or inference."""
        frames = next_obs[:, -1:].float() / 255.0
        var, mean = torch.var_mean(frames, dim=0, correction=0, keepdim=True)
        self.obs_count.add_(len(frames))
        weight = (len(frames) / self.obs_count).float()
        delta = mean - self.obs_mean
        self.obs_var.lerp_(var, weight).add_(delta.square() * weight * (1 - weight))
        self.obs_mean.add_(weight * delta)

    def forward(self, next_obs):
        frames = next_obs[:, -1:].float() / 255.0
        x = ((frames - self.obs_mean) * torch.rsqrt(self.obs_var + 1.0e-8)).clamp(-5, 5)
        with torch.no_grad():
            target = self.target(x)
        return 0.5 * (self.predictor(x) - target).square().mean(-1)

    @torch.no_grad()
    def intrinsic_reward(self, obs, next_obs, actions):
        return self(next_obs)

    def loss(self, obs, next_obs, actions):
        loss = self(next_obs).mean()
        return loss, {"rnd/predictor_loss": loss.detach()}
