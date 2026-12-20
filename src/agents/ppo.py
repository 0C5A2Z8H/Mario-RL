"""Clipped policy and value objectives with independent ICM or RND optimization."""

from collections import defaultdict

import torch

from src.training.acceleration import autocast

from .a2c import explained_variance, normalize


def ppo_objective(model, batch, clip_coef, clip_vloss, norm_adv):
    _, log_prob, entropy, value, _ = model.get_action_and_value(
        batch["obs"], batch["actions"].long(), prev_actions=batch.get("prev_actions")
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
    rnd=None,
    rnd_optimizer=None,
    amp_bf16=False,
):
    if (icm is None) != (icm_optimizer is None):
        raise ValueError("ICM and its optimizer must be supplied together")
    if (rnd is None) != (rnd_optimizer is None):
        raise ValueError("RND and its optimizer must be supplied together")
    if rnd is not None and icm is not None:
        raise ValueError("Choose only one curiosity objective")
    curiosity, auxiliary = (
        (rnd, rnd_optimizer) if rnd is not None else (icm, icm_optimizer)
    )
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
            with autocast(amp_bf16):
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
            if curiosity is not None:
                aux_loss, aux_metrics = curiosity.loss(
                    mb.get("curiosity_obs", mb["obs"]), mb["next_obs"], mb["actions"]
                )
                auxiliary.zero_grad(set_to_none=True)
                aux_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    curiosity.parameters(), max_grad_norm, error_if_nonfinite=True
                )
                auxiliary.step()
                metrics.update(aux_metrics)
            for key, metric in metrics.items():
                totals[key] += metric.detach() * len(indices)
    means = {
        k: (total / (batch_size * num_epochs)).item() for k, total in totals.items()
    }
    means["explained_variance"] = explained_variance(batch["values"], batch["returns"])
    return means
