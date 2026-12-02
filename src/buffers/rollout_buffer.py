"""GAE with separate bootstrap and continuation masks, using real terminal frames."""

import torch


def compute_gae(
    rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95
):
    # Termination erases V(s'); either episode boundary cuts the lambda trace.
    deltas = rewards + gamma * (~terminated) * next_values - values
    continuation = ~(terminated | truncated)
    advantages = torch.empty_like(deltas)
    running = torch.zeros_like(deltas[0])
    for t in reversed(range(len(rewards))):
        running = deltas[t] + gamma * gae_lambda * continuation[t] * running
        advantages[t] = running
    return advantages, advantages + values


class RolloutBuffer:
    def __init__(self):
        self.steps = []

    def add(
        self,
        obs,
        actions,
        rewards,
        values,
        log_probs,
        next_values,
        terminated,
        truncated,
        next_obs=None,
    ):
        step = {
            "obs": obs,
            "actions": actions,
            "rewards": rewards,
            "values": values,
            "log_probs": log_probs,
            "next_values": next_values,
            "terminated": terminated,
            "truncated": truncated,
        }
        if next_obs is not None:
            step["next_obs"] = next_obs
        self.steps.append(
            {
                k: torch.as_tensor(v).detach().to(device="cpu", copy=True)
                for k, v in step.items()
            }
        )

    def finish(self, gamma=0.99, gae_lambda=0.95):
        data = {k: torch.stack([step[k] for step in self.steps]) for k in self.steps[0]}
        data["advantages"], data["returns"] = compute_gae(
            data["rewards"].float(),
            data["values"].float(),
            data.pop("next_values").float(),
            data.pop("terminated").bool(),
            data.pop("truncated").bool(),
            gamma,
            gae_lambda,
        )
        self.steps.clear()
        return {k: v.flatten(0, 1) for k, v in data.items()}
