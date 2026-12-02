from torch import nn
from torch.distributions import Categorical

from .cnn import build_encoder, orthogonal


class ActorCriticNet(nn.Module):
    def __init__(self, backbone="nature", num_actions=7):
        super().__init__()
        self.encoder = build_encoder(backbone)
        self.actor = orthogonal(nn.Linear(512, num_actions), gain=0.01)
        self.critic = orthogonal(nn.Linear(512, 1), gain=1.0)

    def forward(self, obs):
        features = self.encoder(obs)
        return self.actor(features), self.critic(features).squeeze(-1)

    def get_value(self, obs):
        return self.critic(self.encoder(obs)).squeeze(-1)

    def get_action_and_value(self, obs, action=None, deterministic=False):
        logits, value = self(obs)
        policy = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(-1) if deterministic else policy.sample()
        return action, policy.log_prob(action), policy.entropy(), value, policy.probs
