"""Configuration, reproducible checkpoints and shared trainer lifecycle."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT = Path(__file__).resolve().parents[2]
# Phase 2–5 checkpoints predate these opt-in settings.
LEGACY_DEFAULTS = {
    "amp_bf16": False,
    "compile_model": False,
    "action_conditioning": False,
    "random_shift_pad": 0,
}


def load_config(name):
    path = Path(name)
    if not path.is_file():
        path = PROJECT / "configs" / (path.stem + ".yaml")
    cfg = yaml.safe_load(path.read_text())
    parent = cfg.pop("extends", None)
    return (load_config(path.with_name(parent + ".yaml")) if parent else {}) | cfg


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp, pickle_protocol=4)
    os.replace(tmp, path)


def crossed(before, after, interval):
    return before // interval < after // interval


def transition_obs(obs, infos):
    # Autoreset yields reset frames; targets and ICM need the last actual frame.
    if not any("terminal_observation" in info for info in infos):
        return obs
    result = obs.copy()
    for i, info in enumerate(infos):
        if "terminal_observation" in info:
            result[i] = info["terminal_observation"]
    return result


def train(config, root=PROJECT, resume=False, stop_at=None):
    from src.envs.factory import make_vec_env

    from .logger import Logger
    from .train_dqn import DQNTrainer
    from .train_onpolicy import PolicyTrainer

    c = config
    seed = c["seed"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = c["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    path = Path(root) / "checkpoints" / f"{c['run_id']}_{seed}"
    path.mkdir(exist_ok=True, parents=True)
    if (path / "latest.pt").exists() and not resume:
        raise FileExistsError(f"Run already exists at {path}. Use --resume.")
    latest = (
        torch.load(
            path / "latest.pt", map_location="cpu", weights_only=False, mmap=True
        )
        if resume
        else None
    )
    if latest:
        saved = LEGACY_DEFAULTS | latest["config"]
        saved["checkpoint_interval"] = c["checkpoint_interval"]
        if saved != LEGACY_DEFAULTS | c:
            raise ValueError("Resuming requires the original run configuration.")
    target = min(stop_at or c["total_steps"], c["total_steps"])
    if target % c["num_envs"]:
        raise ValueError("Step budget must be divisible by num_envs.")
    if (
        c["algo"] in ("ppo", "a2c")
        and target < c["total_steps"]
        and target % (c["num_envs"] * c["rollout_steps"])
    ):
        raise ValueError("Intermediate stops must align with a complete rollout.")
    opts = {
        k: c[k]
        for k in (
            "max_noop",
            "sticky_prob",
            "skip",
            "max_stuck_steps",
            "reward_mode",
            "stage_strategy",
        )
    }
    vec = make_vec_env(
        c["num_envs"],
        c["stages"],
        seed=seed,
        backend=c["backend"],
        **opts,
    )
    logger = None
    try:
        trainer_cls = (
            DQNTrainer if c["algo"] in ("dqn", "ddqn", "rainbow") else PolicyTrainer
        )
        trainer = trainer_cls(c, torch.device(device))
        obs, _ = vec.reset(seed=seed)
        step, best, wall = 0, (float("-inf"), float("-inf")), 0
        if latest:
            trainer.restore(latest)
            vec.load_state_dict(latest["environment"])
            obs, step = latest["obs"], latest["global_step"]
            best, wall = latest["best"], latest["wall_seconds"]
            # Earlier runs ranked by progress alone. Re-score the saved incumbent
            # under the current protocol before comparing it with new policies.
            if not isinstance(best, tuple):
                best = (float("-inf"), float("-inf"))
                if (path / "best_eval.pt").is_file():
                    from src.eval.evaluate import load_policy

                    incumbent, _, _ = load_policy(path / "best_eval.pt", device=device)
                    best = evaluate_score(incumbent, c)
                    del incumbent
            restore_rng(latest["rng"])
            del latest
        logger = Logger(root, c, step, wall)
        return _run(c, vec, trainer, obs, step, target, best, path, logger)
    finally:
        vec.close()
        if logger:
            logger.close()


def evaluate_score(model, config, logger=None, step=None):
    from src.eval.evaluate import evaluate, evaluation_pool

    scores = []
    with evaluation_pool(config["eval_episodes"], config.get("eval_num_envs")) as pool:
        for stage in config["stages"]:
            result = evaluate(
                model,
                config,
                stage=stage,
                episodes=config["eval_episodes"],
                seed=config["seed"],
                max_steps=config.get("eval_max_steps"),
                pool=pool,
            )
            if logger is not None:
                logger.write(step, "eval", **result)
            scores.append((result["flag_clear_rate"], result["stage_progress_pct"]))
    return tuple(map(float, np.mean(scores, axis=0)))


def _run(c, vec, trainer, obs, step, target, best, path, logger):
    while step < target:
        before = step
        obs, step, metrics = trainer.advance(vec, obs, step, target, logger)
        if crossed(before, step, c["log_interval"]) or step == target:
            logger.training(step, **metrics)
        weights = {
            "config": c,
            "model": trainer.model.state_dict(),
            "global_step": step,
        }
        if getattr(trainer, "curiosity", None) is not None:
            weights[trainer.curiosity_type] = trainer.curiosity.state_dict()
        if crossed(before, step, c["eval_interval"]):
            rng = capture_rng()
            try:
                candidate = evaluate_score(trainer.model, c, logger, step)
            finally:
                restore_rng(rng)
            if candidate > best:
                best = candidate
                atomic_save(weights, path / "best_eval.pt")
        for pct in (10, 30, 60):
            if before * 100 < c["total_steps"] * pct <= step * 100:
                atomic_save(weights, path / f"milestone_{pct}pct.pt")
        if step == c["total_steps"]:
            atomic_save(weights, path / "final.pt")
        if crossed(before, step, c["checkpoint_interval"]) or step == target:
            state = dict(
                weights,
                **trainer.state(),
                environment=vec.state_dict(),
                obs=obs,
                rng=capture_rng(),
                best=best,
                wall_seconds=logger.elapsed,
            )
            atomic_save(state, path / "latest.pt")
            del state
    # Lightweight return keeps the replay allocation out of the caller's lifetime.
    result = {"model": trainer.model.state_dict(), "global_step": step}
    if hasattr(trainer, "target"):
        result["target"] = trainer.target.state_dict()
    if getattr(trainer, "curiosity", None) is not None:
        result[trainer.curiosity_type] = trainer.curiosity.state_dict()
    return result


def log_episodes(logger, step, infos):
    for info in infos:
        final = info.get("final_info", info)
        if "episode_metrics" in final:
            logger.write(
                step,
                "episode",
                stage=final.get("stage_id", "1-1"),
                episode_metrics=final["episode_metrics"],
            )


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--root", type=Path, default=PROJECT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    c = load_config(args.config)
    if args.seed is not None:
        c["seed"] = args.seed
    run_name = f"{c['run_id']}_{c['seed']}"
    directory = args.root / "checkpoints" / run_name
    resume = args.resume and (directory / "latest.pt").is_file()
    if args.resume and not resume:
        log = args.root / "outputs" / "runs" / run_name / "events.jsonl"
        if log.exists() or (directory.is_dir() and any(directory.iterdir())):
            raise FileNotFoundError(f"Run {run_name} has artifacts but no latest.pt")
    train(c, args.root, resume)
