"""Class-conditional Grad-CAM for the encoder's final spatial representation."""

import cv2
import numpy as np
import torch


def grad_cam(model, obs, action=None, prev_action=-1):
    """L^a = ReLU(sum_k mean_ij(d score_a / d A^k_ij) * A^k)."""
    with torch.enable_grad():
        inputs = torch.as_tensor(obs, device=next(model.parameters()).device)
        args = ([prev_action],) if getattr(model, "action_conditioning", False) else ()
        result = model(inputs.unsqueeze(0), *args)
        logits = result[0] if isinstance(result, tuple) else result
        target = int(logits.argmax(-1).item()) if action is None else action
        activation = model.encoder.get_last_conv_activations()
        # Use shift-invariant action advantage (z_a - mean z) for policy logits.
        score = logits[0, target] - logits[0].mean()
        (gradient,) = torch.autograd.grad(score, activation)
        weights = gradient.mean(dim=(-2, -1), keepdim=True)
        heat = (weights * activation).sum(dim=1).clamp_min(0)[0]
        if float(heat.detach().max()) <= 1e-8:
            pos_weights = gradient.clamp_min(0).mean(dim=(-2, -1), keepdim=True)
            heat = (pos_weights * activation).sum(dim=1).clamp_min(0)[0]
        heat = heat.detach().cpu().numpy()
    heat = cv2.resize(
        heat, tuple(reversed(obs.shape[-2:])), interpolation=cv2.INTER_LINEAR
    )
    heat -= heat.min()
    heat /= max(1e-8, heat.max())
    return heat


def render_cam(frame, heat):
    scaled = cv2.resize(heat, (frame.shape[1], frame.shape[0]))
    color = cv2.applyColorMap(
        (255 * np.clip(scaled, 0, 1)).astype("uint8"), cv2.COLORMAP_TURBO
    )
    rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return rgb, cv2.addWeighted(frame, 0.6, rgb, 0.4, 0)


def showcase(rows, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(rows), 3, figsize=(8.2, 2.6 * len(rows)), squeeze=False
    )
    for axis, (label, model, decision) in zip(axes, rows):
        heat = grad_cam(model, decision.obs, decision.action, decision.prev_action)
        rgb, overlay = render_cam(decision.frame, heat)
        for ax, data, title in zip(
            axis, [decision.frame, rgb, overlay], ["NES RGB", "Grad-CAM", "Overlay"]
        ):
            ax.imshow(data)
            ax.set_title(f"{label} · {title}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
