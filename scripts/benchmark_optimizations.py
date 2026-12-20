#!/usr/bin/env python
"""Measure steady-state PPO collection + optimization. No training files are opened."""

import argparse
import gc
import json
import os
import random
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.envs.factory import make_vec_env
from src.training.train_onpolicy import PolicyTrainer
from src.training.utils import load_config

TIERS = {
    "baseline": {"backend": "spawn", "single_pass_gae": False, "fast_pool": False},
    "single_pass": {"backend": "spawn", "single_pass_gae": True, "fast_pool": False},
    "shm": {"backend": "shm", "single_pass_gae": True, "fast_pool": True},
    "bf16": {
        "backend": "shm",
        "single_pass_gae": True,
        "fast_pool": True,
        "amp_bf16": True,
    },
}
ENCODERS = {"nature": "NatureCNN", "impala": "IMPALA-ResNet"}
JSON_PATH = "outputs/optimization_benchmark.json"
FIG_PATH = "report/figures/11_systems_throughput_vram_benchmark.png"


class EpisodeCounter:
    def __init__(self):
        self.count = 0

    def write(self, step, kind, **fields):
        self.count += 1


def timed_iteration(trainer, vec, obs, step):
    """Use the real collector, GAE, full PPO update and host/device transfers."""
    c = trainer.c
    logger = EpisodeCounter()
    cuda = torch.device(trainer.device).type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rollout, obs, end, _ = trainer.collect(vec, obs, step, c["rollout_steps"], logger)
    batch = rollout.finish(c["gamma"], c["gae_lambda"])
    if cuda:
        torch.cuda.synchronize()
    boundary = time.perf_counter()
    metrics = trainer.update(batch)
    if cuda:
        torch.cuda.synchronize()
    stop = time.perf_counter()
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError(f"non-finite optimizer metrics: {metrics}")
    sample = {
        "env_steps": end - step,
        "episodes": logger.count,
        "elapsed_s": stop - start,
        "collect_gae_ms": (boundary - start) * 1000,
        "update_ms": (stop - boundary) * 1000,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
        if cuda
        else None,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if cuda else None,
    }
    return obs, end, sample


def measure(config, warmup, rollouts):
    gc.collect()
    torch.cuda.empty_cache()
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env_options = {
        k: config[k]
        for k in (
            "backend",
            "max_noop",
            "sticky_prob",
            "skip",
            "max_stuck_steps",
            "reward_mode",
            "fast_pool",
        )
    }
    results = []
    with make_vec_env(
        config["num_envs"], config["stages"], seed=seed, **env_options
    ) as vec:
        trainer = PolicyTrainer(config, torch.device("cuda"))
        obs, _ = vec.reset(seed=seed)
        step = 0
        for i in range(warmup + rollouts):
            obs, step, sample = timed_iteration(trainer, vec, obs, step)
            if i >= warmup:
                results.append(sample)
                print(
                    f"  {i - warmup + 1}/{rollouts}  {sample['env_steps'] / sample['elapsed_s']:.1f} steps/s"
                    f"  PPO {sample['update_ms']:.1f} ms  {sample['peak_allocated_mib']:.1f} MiB",
                    flush=True,
                )
    return results


def aggregate(rows):
    summary = []
    for backbone in ENCODERS:
        for tier in TIERS:
            group = [r for r in rows if r["backbone"] == backbone and r["tier"] == tier]
            steps = sum(r["env_steps"] for r in group)
            seconds = sum(r["elapsed_s"] for r in group)
            rate = steps / seconds
            peak = max(r["peak_allocated_mib"] for r in group)
            if tier == "baseline":
                baseline, initial_memory = rate, peak
            updates = [r["update_ms"] for r in group]
            rates = [r["env_steps"] / r["elapsed_s"] for r in group]
            summary.append(
                {
                    "backbone": backbone,
                    "tier": tier,
                    "env_steps": steps,
                    "elapsed_s": seconds,
                    "env_steps_per_second": rate,
                    "rate_std": float(np.std(rates, ddof=1)) if len(group) > 1 else 0.0,
                    "update_ms": float(np.mean(updates)),
                    "update_std_ms": float(np.std(updates, ddof=1))
                    if len(group) > 1
                    else 0.0,
                    "peak_allocated_mib": peak,
                    "speedup": rate / baseline,
                    "vram_reduction_pct": 100 * (1 - peak / initial_memory),
                }
            )
    return summary


def read_progress(path, settings):
    if not path.exists():
        return []
    saved = json.loads(path.read_text())
    previous = saved["method"]
    if (previous | {"start_utc": None}) != (settings | {"start_utc": None}):
        raise ValueError("Benchmark settings differ from the saved progress")
    rows = saved["samples"]
    width = settings["measured_rollouts_per_block"]
    order = [(b, t) for b in ENCODERS for t in TIERS]
    expected = [
        (i, b, t, r)
        for i in range(settings["repeats"])
        for b, t in (order if i % 2 == 0 else reversed(order))
        for r in range(width)
    ]
    actual = [(r["repeat"], r["backbone"], r["tier"], r["rollout"]) for r in rows]
    if len(rows) % width or actual != expected[: len(rows)]:
        raise ValueError("Progress contains an incomplete or out-of-order block")
    if "start_utc" in previous:
        settings["start_utc"] = previous["start_utc"]
    return rows


def save_progress(path, settings, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"method": settings, "samples": rows}, allow_nan=False))
    tmp.replace(path)


def run(root, *, warmup=2, rollouts=8, repeats=2, compile_model=False, progress=None):
    if min(warmup, rollouts, repeats) < 1:
        raise ValueError("warmup, rollouts and repeats must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The benchmark requires CUDA with native BF16 support.")
    torch.set_num_threads(1)
    base = load_config("ppo_1_1")
    method = {
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "nes_py": version("nes-py"),
        "start_utc": datetime.now(UTC).isoformat(),
        **{
            key: base[key]
            for key in (
                "stages",
                "seed",
                "num_envs",
                "skip",
                "max_noop",
                "sticky_prob",
                "rollout_steps",
                "num_epochs",
                "num_minibatches",
                "lr",
            )
        },
        "warmup_rollouts_per_block": warmup,
        "measured_rollouts_per_block": rollouts,
        "repeats": repeats,
        "compile_model": compile_model,
        "tiers": TIERS,
        "timing": "Fixed learning rate. Seed and initialize each block independently. Reverse order on even passes. Exclude startup, warmup, evaluation, logging and checkpoint I/O. Synchronize CUDA at boundaries. Throughput = total decisions / (collection + GAE + PPO wall seconds). Mean update covers all epochs and minibatches. SD across timed rollouts.",
        "memory": "Maximum per-rollout torch.cuda.max_memory_allocated() in MiB after warmup. Allocator reservations are separate. Excludes other processes.",
    }
    rows = read_progress(progress, method) if progress else []
    pairs = [(b, t) for b in ENCODERS for t in TIERS]
    for repeat in range(repeats):
        for backbone, tier in pairs if repeat % 2 == 0 else reversed(pairs):
            if any(
                (r["repeat"], r["backbone"], r["tier"]) == (repeat, backbone, tier)
                for r in rows
            ):
                continue
            print(f"Pass {repeat + 1}/{repeats}  {backbone}  {tier}", flush=True)
            config = (
                base
                | TIERS[tier]
                | {
                    "backbone": backbone,
                    "compile_model": compile_model and tier == "bf16",
                }
            )
            for i, sample in enumerate(measure(config, warmup, rollouts)):
                rows.append(
                    dict(sample, backbone=backbone, tier=tier, repeat=repeat, rollout=i)
                )
            if progress:
                save_progress(progress, method, rows)
    method["end_utc"] = datetime.now(UTC).isoformat()
    data = {"method": method, "summary": aggregate(rows), "samples": rows}
    path = root / JSON_PATH
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    plot(data, root / FIG_PATH)
    print(json.dumps(data["summary"], indent=2))


def plot(data, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    method = data["method"]
    names = [
        "Baseline",
        "+ Single-pass GAE",
        "+ SHM & pooling",
        "+ BF16" + (" & compile" if method["compile_model"] else ""),
    ]
    colors = ["#8799af", "#405d8c", "#087f80", "#b45228"]
    columns = [
        ("env_steps_per_second", "Collection + PPO", "env steps / second", "rate_std"),
        ("update_ms", "One PPO update", "milliseconds", "update_std_ms"),
        ("peak_allocated_mib", "Peak GPU allocation", "MiB", None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.8), layout="constrained")
    y = np.arange(len(names))
    for i, (backbone, label) in enumerate(ENCODERS.items()):
        group = [row for row in data["summary"] if row["backbone"] == backbone]
        for j, (key, title, unit, spread) in enumerate(columns):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title, fontsize=12, weight="bold", pad=12)
            values = np.array([s[key] for s in group])
            errors = (
                np.array([s[spread] for s in group]) if spread else np.zeros(len(group))
            )
            ax.barh(
                y,
                values,
                0.59,
                color=colors,
                xerr=errors if spread else None,
                error_kw={"lw": 1, "ecolor": "#14283e", "capsize": 3},
            )
            limit = max(values + errors) * 1.28
            for r, val in enumerate(values):
                ax.text(
                    val + errors[r] + 0.018 * limit,
                    r,
                    f"{val:,.1f}",
                    va="center",
                    fontsize=10,
                )
            ax.set_xlim(0, limit)
            ax.set_yticks(y, names if j == 0 else [""] * 4)
            ax.set_xlabel(unit)
            ax.invert_yaxis()
            ax.tick_params(length=0)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e3e9ef")
            ax.spines[:].set_visible(False)
        axes[i, 0].set_ylabel(label, weight="bold", labelpad=10, fontsize=12)
    fig.suptitle(
        f"PPO systems benchmark   /   {method['device']}    ·    "
        f"{method['num_envs']} NES workers × {method['rollout_steps']} decisions",
        weight="bold",
        fontsize=15,
    )
    fig.supxlabel(
        "Whiskers show ±1 SD across rollouts.   GPU memory is the PyTorch allocated peak after warmup.",
        fontsize=10,
        color="#3e5267",
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--progress", type=Path, help="Save/resume complete timed blocks here"
    )
    parser.add_argument(
        "--compile-model", action="store_true", help="Compile the BF16 tier only"
    )
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot(json.loads((args.root / JSON_PATH).read_text()), args.root / FIG_PATH)
    else:
        run(
            args.root,
            warmup=args.warmup,
            rollouts=args.rollouts,
            repeats=args.repeats,
            compile_model=args.compile_model,
            progress=args.progress,
        )
