"""Read-only, matched probes for interpreting the World 1-1 decoding audit."""

from collections import deque

import numpy as np
import torch

from src.agents.a2c import normalize
from src.envs.compat import MarioJoypadWrapper
from src.training.train_onpolicy import PolicyTrainer


class ButtonTrace:
    """Keep the complete command prefix and only the final observation window."""

    def __init__(self, window):
        self.actions = []
        self.tail = deque(maxlen=window)

    def add(self, obs, action, info):
        self.actions.append(action)
        self.tail.append((obs.copy(), int(info["frame_max_x"]), int(info["y_pos"])))

    @property
    def start(self):
        return len(self.actions) - len(self.tail)

    def flip(self):
        buttons = MarioJoypadWrapper.buttons
        mask = buttons[self.actions[self.start]] ^ 1
        return buttons.index(mask) if mask in buttons else None


def paired_replay(pool, options, records, traces):
    """Change exactly one A bit at t=T-window. Keep all later commands fixed.

    The reference branch is the actual greedy trajectory. Reproduce its prefix,
    verify the input at the fork, and compare the two observations after the
    intervention *before* sending the same next command to both trajectories.
    """
    cases = [
        (ep, tr)
        for ep, tr in zip(records, traces, strict=True)
        if ep["death_cause"] == "stuck" and len(tr.tail) >= 2 and tr.flip() is not None
    ]
    for first in range(0, len(cases), pool.num_envs):
        group = cases[first : first + pool.num_envs]
        seeds = {i: ep["trial_seed"] for i, (ep, _) in enumerate(group)}
        current = {
            i: pair[0] for i, pair in pool.reset_selected(seeds, options).items()
        }
        t = 0
        while current:
            actions = {}
            for i, obs in current.items():
                ep, trace = group[i]
                action = trace.actions[t]
                if t == trace.start:
                    if not np.array_equal(obs, trace.tail[0][0]):
                        raise RuntimeError("Greedy replay diverged before intervention")
                    ep["button_probe"] = {
                        "decision": t,
                        "original": action,
                        "replacement": trace.flip(),
                        "control_max_x": max(x for _, x, _ in trace.tail),
                        "variant_max_x": 0,
                        "next_y_delta": None,
                    }
                    action = trace.flip()
                actions[i] = action
            for i, (obs, _, term, trunc, info) in pool.step_selected(actions).items():
                ep, trace = group[i]
                if t >= trace.start:
                    result = ep["button_probe"]
                    if t == trace.start:
                        result["same_stack_after_flip"] = np.array_equal(
                            obs, trace.tail[1][0]
                        )
                    if t == trace.start + 1:
                        result["next_y_delta"] = int(info["y_pos"]) - trace.tail[1][2]
                    result["variant_max_x"] = max(
                        result["variant_max_x"], int(info["frame_max_x"])
                    )
                    result["max_x_delta"] = (
                        result["variant_max_x"] - result["control_max_x"]
                    )
                if term or trunc or t + 1 == len(trace.actions):
                    if t < trace.start:
                        raise RuntimeError("Greedy replay ended before intervention")
                    del current[i]
                else:
                    current[i] = obs
            t += 1


class _DiscardEpisodes:
    def write(self, *args, **kwargs):
        pass


def gradient_probe(model, cfg, vec, length=64):
    """Pre-clip encoder gradient norms on a fresh rollout, with no optimizer step.

    At the behavior policy, PPO's unclipped and clipped branches have the
    same first derivative as the A2C surrogate, including the value term.
    """
    device = next(model.parameters()).device
    trainer = PolicyTrainer(cfg | {"num_envs": vec.num_envs}, device)
    trainer.model.load_state_dict(model.state_dict())
    seed = cfg["seed"] + 20000
    torch.manual_seed(seed)
    obs, _ = vec.reset(seed=seed)
    rollout, *_ = trainer.collect(vec, obs, 0, length, _DiscardEpisodes())
    batch = rollout.finish(cfg["gamma"], cfg["gae_lambda"])
    _, log_prob, entropy, value, _ = model.get_action_and_value(
        batch["obs"].to(device), batch["actions"].to(device)
    )
    adv = batch["advantages"].to(device)
    if cfg["norm_adv"]:
        adv = normalize(adv)
    actor = -(adv * log_prob).mean() - cfg["ent_coef"] * entropy.mean()
    critic = (
        0.5 * cfg["vf_coef"] * (value - batch["returns"].to(device)).square().mean()
    )
    parameters = tuple(model.encoder.parameters())
    ga = torch.autograd.grad(actor, parameters, retain_graph=True)
    gv = torch.autograd.grad(critic, parameters)
    a = torch.cat([g.flatten() for g in ga])
    v = torch.cat([g.flatten() for g in gv])
    return {
        "samples": len(adv),
        "seed": seed,
        "num_envs": vec.num_envs,
        "length": length,
        "actor_norm": a.norm().item(),
        "critic_norm": v.norm().item(),
        "cosine": torch.nn.functional.cosine_similarity(a, v, dim=0).item(),
    }
