"""Vanilla, Double and Rainbow-lite share the same weighted TD update."""

import torch
from torch.nn import functional as F

from src.training.acceleration import autocast


def td_targets(rewards, discounts, next_online_q, next_target_q, double_q):
    if double_q:
        # Double Q uses the online model for selection and the lagged model for evaluation.
        action = next_online_q.argmax(-1, keepdim=True)
        next_value = next_target_q.gather(1, action).squeeze(1)
    else:
        next_value = next_target_q.max(-1).values
    return rewards + discounts * next_value


def dqn_update(
    model, target, optimizer, batch, double_q=True, max_grad_norm=10.0, amp_bf16=False
):
    device = next(model.parameters()).device
    x = {
        k: torch.as_tensor(v, device=device) for k, v in batch.items() if k != "indices"
    }
    with torch.no_grad(), autocast(amp_bf16):
        target_q = target(x["next_obs"]).float()
        online_q = model(x["next_obs"]).float() if double_q else None
        expected = td_targets(
            x["rewards"], x["discounts"], online_q, target_q, double_q
        )

    # Keep weight casts from the no-grad target pass out of the backward graph.
    with autocast(amp_bf16):
        q = (
            model(x["obs"])
            .float()
            .gather(1, x["actions"].long().unsqueeze(1))
            .squeeze(1)
        )
    # P(i) changes sampling density; apply the importance correction before reduction.
    errors = expected - q
    loss = (x["weights"] * F.smooth_l1_loss(q, expected, reduction="none")).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm, error_if_nonfinite=True
    )
    optimizer.step()
    metrics = {
        "td_loss": loss.item(),
        "grad_norm": grad.item(),
        "mean_q": q.detach().mean().item(),
    }
    return metrics, errors.detach().abs().cpu().numpy()
