from torch import nn

from .cnn import build_encoder


class QNetwork(nn.Module):
    def __init__(self, backbone="nature", num_actions=7):
        super().__init__()
        self.encoder = build_encoder(backbone)
        self.head = nn.Linear(512, num_actions)

    def forward(self, obs):
        return self.head(self.encoder(obs))


class DuelingQNetwork(nn.Module):
    def __init__(self, backbone="nature", num_actions=7):
        super().__init__()
        self.encoder = build_encoder(backbone)
        self.value = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))
        self.advantage = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, num_actions)
        )

    def forward(self, obs):
        features = self.encoder(obs)
        advantage = self.advantage(features)
        # Center A over actions to identify V and A separately.
        return self.value(features) + advantage - advantage.mean(dim=1, keepdim=True)
