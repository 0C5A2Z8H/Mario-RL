"""Pathak et al. inverse/forward dynamics and discounted-return scaling."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ICMModule(nn.Module):
    def __init__(self, num_actions=7, feature_dim=288, eta=1.0, beta=0.2):
        super().__init__()
        self.num_actions = num_actions
        self.eta = eta
        self.beta = beta
        layers = []
        for in_channels in (4, 32, 32, 32):
            layers.extend(
                [nn.Conv2d(in_channels, 32, 3, stride=2, padding=1), nn.ELU()]
            )
        self.encoder = nn.Sequential(
            *layers, nn.Flatten(), nn.Linear(32 * 6 * 6, feature_dim)
        )
        self.inverse_model = nn.Sequential(
            nn.Linear(2 * feature_dim, 256), nn.ReLU(), nn.Linear(256, num_actions)
        )
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + num_actions, 256),
            nn.ReLU(),
            nn.Linear(256, feature_dim),
        )

    def forward(self, obs, next_obs, actions):
        current = self.encoder(obs.float() / 255.0)
        following = self.encoder(next_obs.float() / 255.0)
        action_vector = F.one_hot(actions.long(), self.num_actions).float()
        inverse_logits = self.inverse_model(torch.cat((current, following), dim=-1))
        prediction = self.forward_model(torch.cat((current, action_vector), dim=-1))
        # Stop target gradient: L_F = ||f(phi(s),a) - sg[phi(s') ]||² / 2.
        forward_error = 0.5 * (prediction - following.detach()).square().sum(-1)
        return inverse_logits, forward_error

    @torch.no_grad()
    def intrinsic_reward(self, obs, next_obs, actions):
        return self.eta * self(obs, next_obs, actions)[1]

    def loss(self, obs, next_obs, actions):
        logits, errors = self(obs, next_obs, actions)
        inverse = F.cross_entropy(logits, actions.long())
        forward = errors.mean()
        loss = (1 - self.beta) * inverse + self.beta * forward
        metrics = {
            "icm/forward_loss": forward.detach(),
            "icm/inverse_loss": inverse.detach(),
            "icm/inverse_acc": (logits.argmax(-1) == actions).float().mean(),
        }
        return loss, metrics


class IntrinsicRewardNormalizer:
    """Parallel Welford moments of discounted intrinsic return, across workers/time."""

    def __init__(self, num_envs, gamma=0.99):
        self.returns = np.zeros(num_envs, dtype=np.float64)
        self.gamma = gamma
        self.count = 1.0e-4
        self.mean = 0.0
        self.m2 = self.count

    def update(self, rewards, episode_ends):
        rewards = np.asarray(rewards, dtype=np.float64)
        self.returns = self.gamma * self.returns + rewards
        batch = self.returns
        count = self.count + batch.size
        delta = batch.mean() - self.mean
        self.m2 += batch.var() * batch.size + delta**2 * self.count * batch.size / count
        self.mean += delta * batch.size / count
        self.count = count
        self.returns[np.asarray(episode_ends, dtype=bool)] = 0
        return (rewards / np.sqrt(self.m2 / self.count + 1.0e-8)).astype(np.float32)

    def state_dict(self):
        return {
            "returns": self.returns.copy(),
            "gamma": self.gamma,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
        }

    def load_state_dict(self, state):
        self.returns = state["returns"].copy()
        self.gamma, self.count, self.mean, self.m2 = (
            state[k] for k in ("gamma", "count", "mean", "m2")
        )
