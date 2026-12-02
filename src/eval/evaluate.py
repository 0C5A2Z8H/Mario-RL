"""Seeded greedy policy evaluation on individual stages and held-out stages."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.envs.factory import ALL_STAGES, make_env
from src.models.actor_critic import ActorCriticNet
from src.models.icm import ICMModule
from src.models.q_network import DuelingQNetwork, QNetwork

PROTOCOLS = {"deterministic": (0, 0.0), "noop": (30, 0.0), "sticky": (30, 0.15)}
Q_ALGOS = {"dqn", "ddqn", "rainbow"}


def load_policy(path, device="cpu"):
    # Full resume files may also contain optimizer, replay, and Python RNG state.
    # Only open locally produced checkpoints. mmap leaves unused storages on disk.
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    return _policy_from_state(state, device)


def _policy_from_state(state, device):
    config = state["config"]
    cls = {"dqn": QNetwork, "ddqn": QNetwork, "rainbow": DuelingQNetwork}.get(
        config["algo"], ActorCriticNet
    )
    model = cls(backbone=config["backbone"])
    model.load_state_dict(state["model"])
    icm = None
    if state.get("icm") is not None:
        icm = ICMModule()
        icm.load_state_dict(state["icm"])
        icm.to(device).eval()
    return model.to(device).eval(), config, icm


def discounted_returns(rewards, gamma):
    """G_t = r_t + gamma G_(t+1), computed independently for each trial."""
    returns = np.empty(len(rewards), dtype=np.float64)
    future = 0.0
    for i in reversed(range(len(rewards))):
        future = rewards[i] + gamma * future
        returns[i] = future
    return returns


@dataclass
class Decision:
    step: int
    frame: np.ndarray
    obs: np.ndarray
    action: int
    value: float
    probabilities: np.ndarray
    x_pos: int
    stage_max_x: int
    intrinsic: float | None


@torch.no_grad()
def episode(
    model,
    config,
    stage,
    *,
    seed,
    max_noop,
    sticky_prob,
    max_steps=None,
    on_decision=None,
    icm=None,
):
    """Run one episode. Frame callbacks see s_t, aligned with its decision."""
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    q_policy = config["algo"] in Q_ALGOS
    env = make_env(
        stage,
        record_rgb=on_decision is not None,
        max_noop=max_noop,
        sticky_prob=sticky_prob,
        reward_mode=config["reward_mode"],
        max_stuck_steps=500,
    )
    device = next(model.parameters()).device
    values, rewards = [], []
    raw_return = 0.0
    try:
        obs, info = env.reset(seed=seed)
        farthest = int(info.get("x_pos", 0))
        while True:
            tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
            out = model(tensor)
            if q_policy:
                logits = out
                value = float(out.max())
            else:
                logits, critic = out
                value = float(critic.item())
            action = int(logits.argmax(-1).item())
            if on_decision is not None:
                frame = info["raw_frame"].copy()
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            rewards.append(float(reward))
            values.append(value)
            raw_return += float(next_info["raw_reward"])
            farthest = max(
                farthest, int(next_info.get("frame_max_x", next_info["x_pos"]))
            )
            if on_decision is not None:
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                intrinsic = None
                if icm is not None:
                    successor = torch.as_tensor(next_obs, device=device).unsqueeze(0)
                    act = torch.tensor([action], device=device)
                    intrinsic = float(
                        icm.intrinsic_reward(tensor, successor, act).item()
                    )
                on_decision(
                    Decision(
                        len(values) - 1,
                        frame,
                        obs,
                        action,
                        value,
                        probs,
                        int(info.get("x_pos", 0)),
                        int(info["stage_max_x"]),
                        intrinsic,
                    )
                )
            obs, info = next_obs, next_info
            if terminated or truncated:
                metrics = dict(info["episode_metrics"])
                break
            if max_steps is not None and len(values) >= max_steps:
                metrics = {
                    "stage_id": stage,
                    "flag_get": int(info["flag_get"]),
                    "max_x_pos": farthest,
                    "terminal_x_pos": int(info["x_pos"]),
                    "death_cause": "step_limit",
                    "stage_progress_pct": 100 * farthest / info["stage_max_x"],
                    "raw_return": raw_return,
                    "shaped_return": sum(rewards),
                    "episode_steps": len(rewards),
                    "game_score": int(info["score"]),
                }
                break
    finally:
        env.close()
    return metrics, values, discounted_returns(rewards, config.get("gamma", 0.99))


def evaluate(
    model, config, *, stage="1-1", protocol="noop", episodes=10, seed=42, max_steps=None
):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    max_noop, sticky_prob = PROTOCOLS[protocol]
    records = []
    value_sum = return_sum = 0.0
    steps = 0
    was_training = model.training
    try:
        model.eval()
        for trial in range(episodes):
            metrics, values, returns = episode(
                model,
                config,
                stage,
                seed=seed + trial,
                max_noop=max_noop,
                sticky_prob=sticky_prob,
                max_steps=max_steps,
            )
            records.append(metrics)
            steps += len(values)
            value_sum += sum(values)
            return_sum += returns.sum()
    finally:
        model.train(was_training)
    means = {
        key: float(np.mean([record[key] for record in records]))
        for key in (
            "max_x_pos",
            "stage_progress_pct",
            "raw_return",
            "game_score",
            "flag_get",
            "episode_steps",
        )
    }
    cleared = [r["episode_steps"] for r in records if r["flag_get"]]
    result = dict(
        stage=stage,
        protocol=protocol,
        episodes=records,
        **means,
        flag_clear_rate=means["flag_get"],
        score=means["game_score"],
        cleared_steps=float(np.mean(cleared)) if cleared else None,
    )
    if config["algo"] in Q_ALGOS:
        result.update(
            predicted_mean_q=value_sum / steps, empirical_mc_return=return_sum / steps
        )
    return result


def evaluate_checkpoint(path, episodes=20, max_steps=None):
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    model, config, _ = _policy_from_state(checkpoint, "cpu")
    global_step = checkpoint["global_step"]
    wall_seconds = checkpoint.get("wall_seconds")
    del checkpoint
    multi = len(config["stages"]) > 1
    for stage in ALL_STAGES if multi else config["stages"]:
        for protocol in ("noop", "sticky") if multi else PROTOCOLS:
            result = evaluate(
                model,
                config,
                stage=stage,
                protocol=protocol,
                episodes=episodes,
                seed=config["seed"] + 10000,
                max_steps=max_steps,
            )
            yield dict(
                run_id=config["run_id"],
                seed=config["seed"],
                algo=config["algo"],
                backbone=config["backbone"],
                reward_mode=config["reward_mode"],
                kind="eval",
                offline=True,
                step=global_step,
                wall_seconds=wall_seconds,
                **result,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in evaluate_checkpoint(args.checkpoint, args.episodes, args.max_steps):
            handle.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
