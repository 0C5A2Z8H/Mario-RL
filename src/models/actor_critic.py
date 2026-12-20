import torch
from torch import nn
from torch.distributions import Categorical

from .cnn import build_encoder, orthogonal


class ActorCriticNet(nn.Module):
    def __init__(self, backbone="nature", num_actions=7, action_conditioning=False):
        super().__init__()
        self.encoder = build_encoder(backbone)
        self.action_conditioning = action_conditioning
        self.num_actions = num_actions
        width = 512 + (num_actions if action_conditioning else 0)
        self.actor = orthogonal(nn.Linear(width, num_actions), gain=0.01)
        self.critic = orthogonal(nn.Linear(width, 1), gain=1.0)

    def features(self, obs, prev_actions=None, *, dense_rows=None):
        h = (
            self.encoder(obs)
            if dense_rows is None
            else self.encoder(obs, dense_rows=dense_rows)
        )
        if not self.action_conditioning:
            return h
        # The reset sentinel -1 encodes all zeros. NOOP (action 0) remains distinct.
        previous = h.new_zeros((len(h), self.num_actions))
        if prev_actions is not None:
            ids = torch.as_tensor(prev_actions, device=h.device).reshape(-1, 1)
            previous[: len(ids)] = ids == torch.arange(
                self.num_actions, device=h.device
            )
        return torch.cat((h, previous), dim=-1)

    def forward(self, obs, prev_actions=None):
        features = self.features(obs, prev_actions)
        return self.actor(features).float(), self.critic(features).squeeze(-1).float()

    def get_value(self, obs, prev_actions=None, *, reference_batch=None):
        # Preserve the original CUDA GEMM dimensions for both dense layers.
        dense_rows = None
        if (
            reference_batch is not None
            and len(obs) < reference_batch
            and obs.is_cuda
            and not torch.is_autocast_enabled("cuda")
        ):
            dense_rows = reference_batch
        features = self.features(obs, prev_actions, dense_rows=dense_rows)
        values = self.critic(features).squeeze(-1).float()
        return values[: len(obs)] if dense_rows is not None else values

    def get_action_and_value(
        self, obs, action=None, deterministic=False, prev_actions=None
    ):
        logits, value = self(obs, prev_actions)
        policy = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(-1) if deterministic else policy.sample()
        return action, policy.log_prob(action), policy.entropy(), value, policy.probs
