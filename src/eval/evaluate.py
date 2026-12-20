"""Seeded policy evaluation on individual stages and held-out stages.

Value-based policies default to greedy argmax Q(s, a); policy-gradient policies
default to seeded stochastic sampling a ~ pi(.|s) so NES button-release dynamics
match training, with an explicit greedy override for diagnostics.
"""

import argparse
import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.envs.factory import ALL_STAGES, make_env
from src.envs.vec_env import DummyVecEnv, SubprocVecEnv
from src.models.actor_critic import ActorCriticNet
from src.models.icm import ICMModule
from src.models.q_network import DuelingQNetwork, QNetwork
from src.models.rnd import RNDModule

PROTOCOLS = {"deterministic": (0, 0.0), "noop": (30, 0.0), "sticky": (30, 0.15)}
Q_ALGOS = {"dqn", "ddqn", "rainbow"}


def load_policy(path, device="cpu"):
    # Full resume files may also contain optimizer, replay, and Python RNG state.
    # Only open locally produced checkpoints. mmap leaves unused storages on disk.
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    return _policy_from_state(state, device)


def _policy_from_state(state, device):
    config = state["config"]
    num_actions = config.get("num_actions", 7)
    cls = ActorCriticNet
    if config["algo"] in Q_ALGOS:
        dueling = config.get("dueling", config["algo"] == "rainbow")
        cls = DuelingQNetwork if dueling else QNetwork
    kwargs = {}
    if cls is ActorCriticNet:
        kwargs["action_conditioning"] = config.get("action_conditioning", False)
    model = cls(backbone=config["backbone"], num_actions=num_actions, **kwargs)
    model.load_state_dict(state["model"])
    curiosity = None
    if state.get("rnd") is not None:
        curiosity = RNDModule()
        curiosity.load_state_dict(state["rnd"])
    elif state.get("icm") is not None:
        curiosity = ICMModule(num_actions=num_actions)
        curiosity.load_state_dict(state["icm"])
    if curiosity is not None:
        curiosity.to(device).eval()
    return model.to(device).eval(), config, curiosity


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
    prev_action: int = -1


@dataclass
class EpisodeTrace:
    farthest: int
    raw_return: float = 0.0
    rewards: list = field(default_factory=list)
    values: list = field(default_factory=list)

    def record(self, reward, value, terminated, truncated, info, max_steps):
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.raw_return += float(info["raw_reward"])
        self.farthest = max(self.farthest, int(info.get("frame_max_x", info["x_pos"])))
        if terminated or truncated:
            metrics = dict(info["episode_metrics"])
        elif max_steps is not None and len(self.values) >= max_steps:
            metrics = {
                "stage_id": info["stage_id"],
                "flag_get": int(info["flag_get"]),
                "max_x_pos": self.farthest,
                "terminal_x_pos": int(info["x_pos"]),
                "death_cause": "step_limit",
                "stage_progress_pct": 100 * self.farthest / info["stage_max_x"],
                "raw_return": self.raw_return,
                "shaped_return": sum(self.rewards),
                "episode_steps": len(self.values),
                "game_score": int(info["score"]),
                "cleared_steps": None,
            }
        else:
            return None
        metrics["stage_progress_pct"] = float(
            np.clip(metrics["stage_progress_pct"], 0, 100)
        )
        return metrics


def _use_greedy(config, greedy=None):
    return (config["algo"] in Q_ALGOS) if greedy is None else bool(greedy)


def _select_action(logits_1d, greedy, generator):
    if greedy:
        return int(logits_1d.argmax(-1).item())
    probs = torch.softmax(logits_1d.detach().float().cpu(), dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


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
    greedy=None,
):
    """Run one episode. Frame callbacks see s_t, aligned with its decision."""
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    q_policy = config["algo"] in Q_ALGOS
    use_greedy = _use_greedy(config, greedy)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    env = make_env(
        stage,
        record_rgb=on_decision is not None,
        max_noop=max_noop,
        sticky_prob=sticky_prob,
        reward_mode=config["reward_mode"],
        max_stuck_steps=500,
    )
    device = next(model.parameters()).device
    try:
        obs, info = env.reset(seed=seed)
        trace = EpisodeTrace(int(info.get("x_pos", 0)))
        previous = -1
        while True:
            tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
            out = (
                model(tensor, [previous])
                if config.get("action_conditioning")
                else model(tensor)
            )
            if q_policy:
                logits = out
                value = float(out.max())
            else:
                logits, critic = out
                value = float(critic.item())
            action = _select_action(logits[0], use_greedy, generator)
            if on_decision is not None:
                frame = info["raw_frame"].copy()
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            metrics = trace.record(
                reward, value, terminated, truncated, next_info, max_steps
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
                        len(trace.values) - 1,
                        frame,
                        obs,
                        action,
                        value,
                        probs,
                        int(info.get("x_pos", 0)),
                        int(info["stage_max_x"]),
                        intrinsic,
                        previous,
                    )
                )
            previous = next_info["executed_action"]
            obs, info = next_obs, next_info
            if metrics is not None:
                break
    finally:
        env.close()
    return (
        metrics,
        trace.values,
        discounted_returns(trace.rewards, config.get("gamma", 0.99)),
    )


class EvaluationEnv:
    """Keep an emulator warm between trials and rebuild when the protocol changes."""

    def __init__(self):
        self.env = None
        self.settings = None

    def reset(self, *, seed, options):
        if self.settings != options:
            self.close()
            self.env = make_env(**options)
            self.settings = dict(options)
        return self.env.reset(seed=seed)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        if self.env is not None:
            self.env.close()


def evaluation_pool(episodes, num_envs=None):
    width = min(episodes, 10 if num_envs is None else num_envs)
    if width < 1:
        raise ValueError("episodes and num_envs must be positive")
    cls = DummyVecEnv if width == 1 else SubprocVecEnv
    return cls([EvaluationEnv] * width)


@torch.no_grad()
def _batched_trials(
    model,
    config,
    stage,
    protocol,
    episodes,
    seed,
    max_steps,
    pool,
    greedy=None,
    on_step=None,
):
    max_noop, sticky_prob = PROTOCOLS[protocol]
    options = {
        "stage": stage,
        "max_noop": max_noop,
        "sticky_prob": sticky_prob,
        "max_stuck_steps": 500,
        "reward_mode": config["reward_mode"],
    }
    device = next(model.parameters()).device
    gamma = config.get("gamma", 0.99)
    use_greedy = _use_greedy(config, greedy)
    observations, traces, trial_ids, generators = {}, {}, {}, {}
    previous = {}
    completed = [None] * episodes
    next_trial = 0
    while True:
        # A free slot takes the next trial ID. Its seed depends only on that ID.
        free = [i for i in range(pool.num_envs) if i not in observations]
        seeds = {}
        for slot in free[: episodes - next_trial]:
            trial_seed = int(seed + next_trial)
            trial_ids[slot] = next_trial
            seeds[slot] = trial_seed
            generators[slot] = torch.Generator(device="cpu").manual_seed(trial_seed)
            next_trial += 1
        if seeds:
            for slot, (obs, info) in pool.reset_selected(seeds, options).items():
                observations[slot] = obs
                previous[slot] = -1
                traces[slot] = EpisodeTrace(int(info.get("x_pos", 0)))
        if not observations:
            break
        slots = list(observations)
        batch = np.stack([observations[i] for i in slots])
        inputs = torch.as_tensor(batch, device=device)
        if config.get("action_conditioning"):
            out = model(inputs, [previous[i] for i in slots])
        else:
            out = model(inputs)
        if config["algo"] in Q_ALGOS:
            logits, values = out, out.max(dim=-1).values
        else:
            logits, values = out
        if use_greedy:
            actions = dict(zip(slots, logits.argmax(-1).tolist(), strict=True))
        else:
            logits_cpu = logits.detach().float().cpu()
            actions = {
                slot: _select_action(logits_cpu[row], False, generators[slot])
                for row, slot in enumerate(slots)
            }
        transitions = pool.step_selected(actions)
        if on_step is not None:
            probabilities = logits.float().cpu().softmax(-1).numpy()
        for row, (slot, value) in enumerate(zip(slots, values.tolist(), strict=True)):
            obs, reward, term, trunc, info = transitions[slot]
            if on_step is not None:
                on_step(
                    trial_ids[slot], batch[row], actions[slot], probabilities[row], info
                )
            trace = traces[slot]
            metrics = trace.record(reward, value, term, trunc, info, max_steps)
            if metrics is None:
                observations[slot] = obs
                previous[slot] = info["executed_action"]
            else:
                trial = trial_ids[slot]
                metrics["trial_seed"] = seed + trial
                completed[trial] = (
                    metrics,
                    sum(trace.values),
                    discounted_returns(trace.rewards, gamma).sum(),
                )
                del observations[slot], traces[slot], trial_ids[slot], generators[slot]
    return completed


def evaluate(
    model,
    config,
    *,
    stage="1-1",
    protocol="noop",
    episodes=10,
    seed=42,
    max_steps=None,
    num_envs=None,
    pool=None,
    greedy=None,
    on_step=None,
):
    """Batched policy evaluation in the caller; seeded NES trials stay in CPU workers."""
    if episodes < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("episodes and max_steps must be positive")
    use_greedy = _use_greedy(config, greedy)
    was_training = model.training
    try:
        model.eval()
        context = (
            evaluation_pool(episodes, num_envs) if pool is None else nullcontext(pool)
        )
        with context as envs:
            trials = _batched_trials(
                model,
                config,
                stage,
                protocol,
                episodes,
                seed,
                max_steps,
                envs,
                greedy=use_greedy,
                on_step=on_step,
            )
    finally:
        model.train(was_training)
    records = [trial[0] for trial in trials]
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
        decoding="greedy" if use_greedy else "stochastic",
        episodes=records,
        **means,
        flag_clear_rate=means["flag_get"],
        score=means["game_score"],
        cleared_steps=float(np.mean(cleared)) if cleared else None,
    )
    if config["algo"] in Q_ALGOS:
        steps = sum(r["episode_steps"] for r in records)
        result.update(
            predicted_mean_q=sum(t[1] for t in trials) / steps,
            empirical_mc_return=sum(t[2] for t in trials) / steps,
        )
    return result


def evaluate_checkpoint(
    path, episodes=20, max_steps=None, *, num_envs=None, device="auto", greedy=None
):
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config, _ = _policy_from_state(checkpoint, device)
    global_step = checkpoint["global_step"]
    wall_seconds = checkpoint.get("wall_seconds")
    del checkpoint
    multi = len(config["stages"]) > 1
    with evaluation_pool(episodes, num_envs) as pool:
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
                    pool=pool,
                    greedy=greedy,
                )
                yield dict(
                    run_id=config["run_id"],
                    seed=config["seed"],
                    algo=config["algo"],
                    backbone=config["backbone"],
                    reward_mode=config["reward_mode"],
                    kind="eval",
                    offline=True,
                    checkpoint_name=Path(path).name,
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
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--num-envs", type=int, help="Parallel NES workers (default up to 10)"
    )
    decoding = parser.add_mutually_exclusive_group()
    decoding.add_argument(
        "--greedy", action="store_true", help="Force greedy argmax decoding"
    )
    decoding.add_argument(
        "--stochastic",
        action="store_true",
        help="Force stochastic softmax/categorical sampling",
    )
    args = parser.parse_args()
    greedy = True if args.greedy else (False if args.stochastic else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in evaluate_checkpoint(
            args.checkpoint,
            args.episodes,
            args.max_steps,
            num_envs=args.num_envs,
            device=args.device,
            greedy=greedy,
        ):
            handle.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
