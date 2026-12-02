"""Clipped policy and value objectives with optional independent ICM optimization."""

from collections import defaultdict

import torch

from .a2c import explained_variance, normalize


def ppo_objective(model, batch, clip_coef, clip_vloss, norm_adv):
    _, log_prob, entropy, value, _ = model.get_action_and_value(
        batch["obs"], batch["actions"].long()
    )
    log_ratio = log_prob - batch["log_probs"]
    ratio = log_ratio.exp()
    adv = normalize(batch["advantages"]) if norm_adv else batch["advantages"]
    # L_clip = -E[min(r A, clip(r,1-eps,1+eps) A)].
    policy_loss = -torch.minimum(
        ratio * adv, ratio.clamp(1 - clip_coef, 1 + clip_coef) * adv
    ).mean()
    value_error = (value - batch["returns"]).square()
    if clip_vloss:
        clipped_value = batch["values"] + (value - batch["values"]).clamp(
            -clip_coef, clip_coef
        )
        value_error = torch.maximum(
            value_error, (clipped_value - batch["returns"]).square()
        )
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean()
        clip_fraction = ((ratio - 1).abs() > clip_coef).float().mean()
    return {
        "policy_loss": policy_loss,
        "value_loss": 0.5 * value_error.mean(),
        "entropy": entropy.mean(),
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
    }


def ppo_update(
    model,
    optimizer,
    batch,
    *,
    num_epochs=4,
    num_minibatches=8,
    clip_coef=0.15,
    clip_vloss=True,
    vf_coef=0.5,
    ent_coef=0.01,
    max_grad_norm=0.5,
    norm_adv=True,
    icm=None,
    icm_optimizer=None,
):
    if (icm is None) != (icm_optimizer is None):
        raise ValueError("ICM and its optimizer must be supplied together")
    device = next(model.parameters()).device
    batch_size = len(batch["actions"])
    if min(batch_size, num_epochs, num_minibatches) < 1:
        raise ValueError(
            "PPO requires a positive batch size, epoch and minibatch count"
        )
    totals = defaultdict(float)
    for _ in range(num_epochs):
        order = torch.randperm(batch_size)
        for indices in order.tensor_split(min(num_minibatches, batch_size)):
            # Keep the full rollout on host; stage only this minibatch on the GPU.
            mb = {name: tensor[indices].to(device) for name, tensor in batch.items()}
            metrics = ppo_objective(model, mb, clip_coef, clip_vloss, norm_adv)
            loss = (
                metrics["policy_loss"]
                + vf_coef * metrics["value_loss"]
                - ent_coef * metrics["entropy"]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            if icm is not None:
                icm_loss, icm_metrics = icm.loss(
                    mb["obs"], mb["next_obs"], mb["actions"]
                )
                icm_optimizer.zero_grad(set_to_none=True)
                icm_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    icm.parameters(), max_grad_norm, error_if_nonfinite=True
                )
                icm_optimizer.step()
                metrics.update(icm_metrics)
            for key, metric in metrics.items():
                totals[key] += metric.detach() * len(indices)
    means = {
        k: (total / (batch_size * num_epochs)).item() for k, total in totals.items()
    }
    means["explained_variance"] = explained_variance(batch["values"], batch["returns"])
    return means
