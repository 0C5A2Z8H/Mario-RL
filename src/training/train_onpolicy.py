"""Synchronous on-policy collection. Bootstrap truncations using the terminal frame."""

import numpy as np
import torch

from src.agents.a2c import a2c_update
from src.agents.ppo import ppo_update
from src.buffers.rollout_buffer import RolloutBuffer
from src.models.actor_critic import ActorCriticNet
from src.models.icm import ICMModule, IntrinsicRewardNormalizer
from src.training.utils import cli, log_episodes, transition_obs


class PolicyTrainer:
    def __init__(self, c, device):
        self.c, self.device = c, device
        self.model = ActorCriticNet(
            backbone=c["backbone"], num_actions=c["num_actions"]
        ).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=c["lr"], eps=c["adam_eps"]
        )
        self.icm = None
        if c.get("icm"):
            self.episode_returns = np.zeros(c["num_envs"], np.float64)
            self.icm = ICMModule(num_actions=c["num_actions"], beta=c["icm_beta"]).to(
                device
            )
            self.icm_optimizer = torch.optim.Adam(
                self.icm.parameters(), lr=c["lr"], eps=c["adam_eps"]
            )
            self.normalizer = IntrinsicRewardNormalizer(c["num_envs"], gamma=c["gamma"])

    @torch.no_grad()
    def collect(self, vec, obs, step, length, logger):
        rollout, intrinsic = RolloutBuffer(), []
        for _ in range(length):
            inputs = torch.as_tensor(obs, device=self.device)
            actions, log_probs, _, values, _ = self.model.get_action_and_value(inputs)
            new, rewards, terms, truncs, infos = vec.step(actions.cpu().numpy())
            last = transition_obs(new, infos)
            successor = torch.as_tensor(last, device=self.device)
            next_values = self.model.get_value(successor)
            if self.icm is not None:
                raw = (
                    self.icm.intrinsic_reward(inputs, successor, actions).cpu().numpy()
                )
                normalized = self.normalizer.update(raw, np.logical_or(terms, truncs))
                rewards = rewards + self.c["intrinsic_coef"] * normalized
                intrinsic.append((float(raw.mean()), float(raw.max())))
                self.episode_returns += rewards
                for i in np.flatnonzero(terms | truncs):
                    metrics = infos[i]["final_info"]["episode_metrics"]
                    metrics["extrinsic_return"] = metrics["shaped_return"]
                    metrics["shaped_return"] = float(self.episode_returns[i])
                    self.episode_returns[i] = 0.0
            rollout.add(
                obs,
                actions,
                rewards,
                values,
                log_probs,
                next_values,
                terms,
                truncs,
                next_obs=last if self.icm is not None else None,
            )
            step += len(new)
            log_episodes(logger, step, infos)
            obs = new
        return rollout, obs, step, intrinsic

    def advance(self, vec, obs, step, stop, logger):
        c = self.c
        # Anneal with the global budget, including after a restart.
        lr = float(np.interp(step, [0, c["total_steps"]], [c["lr"], c["lr_final"]]))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        length = min(c["rollout_steps"], (stop - step) // c["num_envs"])
        rollout, obs, step, intrinsic = self.collect(vec, obs, step, length, logger)
        batch = rollout.finish(c["gamma"], c["gae_lambda"])
        kwargs = {
            key: c[key] for key in ("vf_coef", "ent_coef", "max_grad_norm", "norm_adv")
        }
        if c["algo"] == "a2c":
            metrics = a2c_update(self.model, self.optimizer, batch, **kwargs)
        else:
            kwargs.update(
                {
                    k: c[k]
                    for k in (
                        "num_epochs",
                        "num_minibatches",
                        "clip_coef",
                        "clip_vloss",
                    )
                }
            )
            metrics = ppo_update(
                self.model,
                self.optimizer,
                batch,
                icm=self.icm,
                icm_optimizer=getattr(self, "icm_optimizer", None),
                **kwargs,
            )
        if intrinsic:
            metrics["icm/intrinsic_reward_mean"] = float(
                np.mean([mean for mean, _ in intrinsic])
            )
            metrics["icm/intrinsic_reward_max"] = max(peak for _, peak in intrinsic)
        return obs, step, dict(metrics, lr=lr)

    def state(self):
        state = {"optimizer": self.optimizer.state_dict()}
        if self.icm is not None:
            state.update(
                icm_optimizer=self.icm_optimizer.state_dict(),
                normalizer=self.normalizer.state_dict(),
                episode_returns=self.episode_returns.copy(),
            )
        return state

    def restore(self, data):
        self.model.load_state_dict(data["model"])
        self.optimizer.load_state_dict(data["optimizer"])
        if self.icm is not None:
            self.icm.load_state_dict(data["icm"])
            self.icm_optimizer.load_state_dict(data["icm_optimizer"])
            self.normalizer.load_state_dict(data["normalizer"])
            self.episode_returns[:] = data["episode_returns"]


if __name__ == "__main__":
    cli()
