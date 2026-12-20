"""One synchronous, unclipped actor–critic update per rollout."""

import torch

from src.training.acceleration import autocast


def explained_variance(predictions, returns):
    # A constant target has no variance to explain; use a finite logging convention.
    variance = returns.var(unbiased=False)
    if variance <= 1.0e-12:
        return 0.0
    return (1 - (returns - predictions).var(unbiased=False) / variance).item()


def normalize(advantages):
    return (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)


def a2c_update(
    model,
    optimizer,
    batch,
    *,
    norm_adv=True,
    vf_coef=0.5,
    ent_coef=0.01,
    max_grad_norm=0.5,
    amp_bf16=False,
):
    device = next(model.parameters()).device
    obs, actions = batch["obs"].to(device), batch["actions"].to(device).long()
    with autocast(amp_bf16):
        _, log_prob, entropy, value, _ = model.get_action_and_value(
            obs, actions, prev_actions=batch.get("prev_actions")
        )
    adv = batch["advantages"].to(device)
    if norm_adv:
        adv = normalize(adv)
    returns = batch["returns"].to(device)
    # Maximize E[log pi(a|s) A] + c_ent H(pi); regress V to the detached lambda return.
    policy_loss = -(log_prob * adv).mean()
    value_loss = 0.5 * (returns - value).square().mean()
    entropy = entropy.mean()
    loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm, error_if_nonfinite=True
    )
    optimizer.step()
    # A2C has a single update. Measure drift after that update using stored behavior log pi.
    # The clip fraction counts ratios outside PPO's reference interval for comparison.
    with torch.no_grad(), autocast(amp_bf16):
        updated = model.get_action_and_value(
            obs, actions, prev_actions=batch.get("prev_actions")
        )[1]
        log_ratio = updated - batch["log_probs"].to(device)
        change = log_ratio.expm1()
    return {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "grad_norm": grad.item(),
        "explained_variance": explained_variance(batch["values"], batch["returns"]),
        "approx_kl": (change - log_ratio).mean().item(),
        "clip_fraction": (change.abs() > 0.15).float().mean().item(),
    }
