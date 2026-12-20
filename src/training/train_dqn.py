"""Shared off-policy interaction loop for DQN, Double DQN and Rainbow-lite."""

from copy import deepcopy

import numpy as np
import torch

from src.agents.dqn import dqn_update
from src.buffers.replay_buffer import (
    NStepAccumulator,
    PrioritizedReplayBuffer,
    ReplayBuffer,
)
from src.models.q_network import DuelingQNetwork, QNetwork
from src.training.acceleration import autocast, configure_acceleration
from src.training.utils import cli, crossed, log_episodes, transition_obs


class DQNTrainer:
    def __init__(self, c, device):
        self.c, self.device = c, device
        net = DuelingQNetwork if c["dueling"] else QNetwork
        self.model = net(backbone=c["backbone"], num_actions=c["num_actions"]).to(
            device
        )
        self.target = deepcopy(self.model).eval().requires_grad_(False)
        self.amp = configure_acceleration(c, device, self.model, self.target)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=c["lr"], eps=c["adam_eps"]
        )
        if c["prioritized"]:
            self.replay = PrioritizedReplayBuffer(
                c["buffer_size"], seed=c["seed"], alpha=c["per_alpha"]
            )
        else:
            self.replay = ReplayBuffer(c["buffer_size"], seed=c["seed"])
        self.queue = NStepAccumulator(c["num_envs"], c["n_step"], c["gamma"])
        self.metrics = {}

    def advance(self, vec, obs, step, stop, logger):
        c = self.c
        epsilon = np.interp(
            step, [0, c["exploration_steps"]], [c["epsilon_start"], c["epsilon_end"]]
        )
        random_mask = np.random.random(len(obs)) < epsilon
        actions = np.random.randint(c["num_actions"], size=len(obs))
        if not random_mask.all():
            with torch.no_grad(), autocast(self.amp):
                x = torch.as_tensor(obs[~random_mask], device=self.device)
                actions[~random_mask] = self.model(x).argmax(1).cpu().numpy()
        next_obs, rewards, terms, truncs, infos = vec.step(actions)
        last_obs = transition_obs(next_obs, infos)
        for i, action in enumerate(actions):
            for transition in self.queue.add(
                i, obs[i], action, rewards[i], last_obs[i], terms[i], truncs[i]
            ):
                self.replay.add(transition)
        end = step + len(obs)
        beta = c["per_beta_start"] + (1 - c["per_beta_start"]) * end / c["total_steps"]
        freq = c["env_steps_per_update"]
        if len(self.replay) >= c["batch_size"]:
            first = max(step // freq + 1, (c["learning_starts"] + freq - 1) // freq)
            for _ in range(first, end // freq + 1):
                batch = self.replay.sample(c["batch_size"], beta=beta)
                self.metrics, td = dqn_update(
                    self.model,
                    self.target,
                    self.optimizer,
                    batch,
                    double_q=c["double_q"],
                    max_grad_norm=c["max_grad_norm"],
                    amp_bf16=self.amp,
                )
                if c["prioritized"]:
                    self.replay.update_priorities(batch["indices"], td)
        if crossed(step, end, c["target_update_freq"]):
            self.target.load_state_dict(self.model.state_dict())
        log_episodes(logger, end, infos)
        return next_obs, end, dict(self.metrics, epsilon=epsilon, per_beta=beta)

    def state(self):
        return {
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "replay": self.replay.state_dict(),
            "n_step": self.queue.state_dict(),
            "metrics": self.metrics,
        }

    def restore(self, data):
        self.model.load_state_dict(data["model"])
        self.target.load_state_dict(data["target"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.queue.load_state_dict(data["n_step"])
        self.replay.load_state_dict(data["replay"])
        self.metrics = data["metrics"]


if __name__ == "__main__":
    cli()
