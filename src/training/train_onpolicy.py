"""Synchronous on-policy collection. Bootstrap truncations using the terminal frame."""

import numpy as np
import torch

from src.agents.a2c import a2c_update
from src.agents.ppo import ppo_update
from src.buffers.rollout_buffer import RolloutBuffer
from src.models.actor_critic import ActorCriticNet
from src.models.augmentation import RandomShiftAug
from src.models.icm import ICMModule, IntrinsicRewardNormalizer
from src.models.rnd import RNDModule
from src.training.acceleration import autocast, configure_acceleration
from src.training.utils import cli, log_episodes, transition_obs


class PolicyTrainer:
    def __init__(self, c, device):
        self.c, self.device = c, device
        conditioned = c.get("action_conditioning", False)
        self.prev_actions = (
            np.full(c["num_envs"], -1, np.int64) if conditioned else None
        )
        self.model = ActorCriticNet(
            backbone=c["backbone"],
            num_actions=c["num_actions"],
            action_conditioning=conditioned,
        ).to(device)
        self.amp = configure_acceleration(c, device, self.model)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=c["lr"], eps=c["adam_eps"]
        )
        self.augment = RandomShiftAug(c.get("random_shift_pad", 0))
        self.curiosity_type = c.get("curiosity_type", "icm" if c.get("icm") else None)
        self.icm = self.rnd = None
        if self.curiosity_type == "icm":
            self.icm = ICMModule(
                num_actions=c["num_actions"], beta=c.get("icm_beta", 0.2)
            ).to(device)
        elif self.curiosity_type == "rnd":
            self.rnd = RNDModule().to(device)
        elif self.curiosity_type is not None:
            raise ValueError(f"unknown curiosity_type {self.curiosity_type!r}")
        self.curiosity = self.rnd if self.rnd is not None else self.icm
        if self.curiosity is not None:
            if c["algo"] != "ppo":
                raise ValueError("curiosity updates require PPO")
            self.episode_returns = np.zeros(c["num_envs"], np.float64)
            self.curiosity_optimizer = torch.optim.Adam(
                [p for p in self.curiosity.parameters() if p.requires_grad],
                lr=c["lr"],
                eps=c["adam_eps"],
            )
            self.normalizer = IntrinsicRewardNormalizer(c["num_envs"], gamma=c["gamma"])

    def _intrinsic(self, inputs, successor, actions, rewards, ends, infos):
        if self.rnd is not None:
            self.rnd.update_observation_stats(successor)
        raw = self.curiosity.intrinsic_reward(inputs, successor, actions).cpu().numpy()
        normalized = self.normalizer.update(raw, ends)
        rewards = rewards + self.c["intrinsic_coef"] * normalized
        self.episode_returns += rewards
        for i in np.flatnonzero(ends):
            metrics = infos[i]["final_info"]["episode_metrics"]
            metrics["extrinsic_return"] = metrics["shaped_return"]
            metrics["shaped_return"] = float(self.episode_returns[i])
            self.episode_returns[i] = 0.0
        return rewards, (float(raw.mean()), float(raw.max()))

    def _bootstrap(self, successor, executed, terms, truncs, infos):
        if successor is not None:
            with autocast(self.amp):
                return self.model.get_value(self.augment(successor), executed)
        # Non-boundaries reuse the next action's value in RolloutBuffer.finish.
        next_values = torch.zeros(len(infos))
        slots = np.flatnonzero(truncs & ~terms)
        if len(slots):
            terminal = np.stack([infos[i]["terminal_observation"] for i in slots])
            history = executed[slots] if executed is not None else None
            with autocast(self.amp):
                inputs = self.augment(torch.as_tensor(terminal, device=self.device))
                next_values[slots] = self.model.get_value(
                    inputs, history, reference_batch=len(infos)
                ).cpu()
        return next_values

    @torch.no_grad()
    def collect(self, vec, obs, step, length, logger):
        reuse = self.c.get("single_pass_gae", True)
        rollout, intrinsic = RolloutBuffer(reuse_values=reuse), []
        for t in range(length):
            inputs = torch.as_tensor(obs, device=self.device)
            # Draw once per decision. PPO sees the very same crop in every epoch.
            policy_obs = self.augment(inputs)
            with autocast(self.amp):
                actions, log_probs, _, values, _ = self.model.get_action_and_value(
                    policy_obs, prev_actions=self.prev_actions
                )
            requested = actions.cpu().numpy()
            new, rewards, terms, truncs, infos = vec.step(requested)
            executed = None
            if self.prev_actions is not None:
                executed = np.array(
                    [
                        info.get("executed_action", a)
                        for info, a in zip(infos, requested, strict=True)
                    ]
                )
            full = not reuse or t == length - 1
            last = successor = None
            if full or self.curiosity is not None:
                last = transition_obs(new, infos)
                successor = torch.as_tensor(last, device=self.device)
            next_values = self._bootstrap(
                successor if full else None, executed, terms, truncs, infos
            )
            if self.curiosity is not None:
                rewards, stats = self._intrinsic(
                    inputs, successor, actions, rewards, terms | truncs, infos
                )
                intrinsic.append(stats)
            rollout.add(
                policy_obs if self.augment.pad else obs,
                actions,
                rewards,
                values,
                log_probs,
                next_values,
                terms,
                truncs,
                next_obs=last if self.curiosity is not None else None,
                prev_actions=self.prev_actions,
                curiosity_obs=obs
                if self.augment.pad and self.icm is not None
                else None,
            )
            if executed is not None:
                executed[terms | truncs] = -1
                self.prev_actions = executed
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
        metrics = self.update(batch)
        if intrinsic:
            metrics[f"{self.curiosity_type}/intrinsic_reward_mean"] = float(
                np.mean([mean for mean, _ in intrinsic])
            )
            metrics[f"{self.curiosity_type}/intrinsic_reward_max"] = max(
                peak for _, peak in intrinsic
            )
        return obs, step, dict(metrics, lr=lr)

    def update(self, batch):
        """One complete rollout update, also timed by the systems benchmark."""
        c = self.c
        kwargs = {
            key: c[key] for key in ("vf_coef", "ent_coef", "max_grad_norm", "norm_adv")
        }
        kwargs["amp_bf16"] = self.amp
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
            if self.curiosity is not None:
                kwargs[self.curiosity_type] = self.curiosity
                kwargs[f"{self.curiosity_type}_optimizer"] = self.curiosity_optimizer
            metrics = ppo_update(self.model, self.optimizer, batch, **kwargs)
        return metrics

    def state(self):
        state = {"optimizer": self.optimizer.state_dict()}
        if self.prev_actions is not None:
            state["prev_actions"] = self.prev_actions.copy()
        if self.curiosity is not None:
            state[f"{self.curiosity_type}_optimizer"] = (
                self.curiosity_optimizer.state_dict()
            )
            state.update(
                normalizer=self.normalizer.state_dict(),
                episode_returns=self.episode_returns.copy(),
            )
        return state

    def restore(self, data):
        self.model.load_state_dict(data["model"])
        self.optimizer.load_state_dict(data["optimizer"])
        if self.prev_actions is not None:
            self.prev_actions[:] = data["prev_actions"]
        if self.curiosity is not None:
            self.curiosity.load_state_dict(data[self.curiosity_type])
            self.curiosity_optimizer.load_state_dict(
                data[f"{self.curiosity_type}_optimizer"]
            )
            self.normalizer.load_state_dict(data["normalizer"])
            self.episode_returns[:] = data["episode_returns"]


if __name__ == "__main__":
    cli()
