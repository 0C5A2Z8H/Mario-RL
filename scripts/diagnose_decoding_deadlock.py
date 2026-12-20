#!/usr/bin/env python
"""Paired, read-only decoding audit on World 1-1 using Phase 5 trial seeds."""

import argparse
import json
import os
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.decoding_probes import ButtonTrace, gradient_probe, paired_replay
from src.envs.compat import MarioJoypadWrapper
from src.envs.factory import make_vec_env
from src.eval.evaluate import PROTOCOLS, evaluate, evaluation_pool, load_policy

RUNS = {
    "main_ppo": (42, 123, 2026),
    "main_a2c": (42, 123, 2026),
    "multi_ppo_impala": (42,),
}
LABELS = {"main_ppo": "PPO", "main_a2c": "A2C", "multi_ppo_impala": "IMPALA"}
ACTIONS = ["Idle", "R", "R+A", "R+B", "R+A+B", "A", "L"]
A_PRESSED = np.array([bool(button & 1) for button in MarioJoypadWrapper.buttons])
WINDOW = 64
JSON_PATH = "outputs/decoding_diagnostics.json"
FIG_PATH = "report/figures/10_diag_greedy_vs_stochastic_deadlock.png"


class DecisionTail:
    """Keep a small terminal window per trial. No RGB frames or logits on disk."""

    def __init__(self, window=WINDOW):
        self.records = deque(maxlen=window)

    def add(self, obs, requested, probabilities, info):
        static = np.array_equal(obs[:-1], obs[1:])
        self.records.append((requested, info["executed_action"], probabilities, static))

    def summary(self):
        requests, actions, probs, static = zip(*self.records, strict=True)
        return {
            "steps": len(actions),
            "requested_counts": np.bincount(requests, minlength=len(ACTIONS)).tolist(),
            "executed_counts": np.bincount(actions, minlength=len(ACTIONS)).tolist(),
            "held_a_pct": 100 * float(A_PRESSED[list(actions)].mean()),
            "static_stack_pct": 100 * float(np.mean(static)),
            "mean_probabilities": np.mean(probs, axis=0, dtype=float).tolist(),
        }


def summarize(records):
    stuck = [ep for ep in records if ep["death_cause"] == "stuck"]
    counts = Counter(str(ep["terminal_x_pos"]) for ep in stuck)
    return {
        "n": len(records),
        "clears": sum(ep["flag_get"] for ep in records),
        "flag_pct": 100 * float(np.mean([ep["flag_get"] for ep in records])),
        "stage_progress_pct": float(
            np.mean([ep["stage_progress_pct"] for ep in records])
        ),
        "max_x_pos": float(np.mean([ep["max_x_pos"] for ep in records])),
        "stuck": len(stuck),
        "stuck_pct": 100 * len(stuck) / len(records),
        "stuck_x_counts": dict(counts.most_common()),
    }


def training_context(root):
    """Read-only training diagnostics. Keep them separate from offline trials."""
    context = {}
    for path in sorted((root / "outputs/runs").glob("main_*/events.jsonl")):
        last = deque(maxlen=10)
        window = deque(maxlen=100)
        first_half = None
        with path.open() as fh:
            for line in fh:
                row = json.loads(line)
                if row["kind"] == "train":
                    last.append(row)
                if row["kind"] == "episode" and first_half is None:
                    window.append(row["episode_metrics"]["flag_get"])
                    if len(window) == 100 and sum(window) >= 50:
                        first_half = row["step"]
        if last:
            fields = [
                "explained_variance",
                "entropy",
                "value_loss",
                "grad_norm",
                "approx_kl",
                "clip_fraction",
            ]
            context[path.parent.name] = {
                "first_train_50_flags_in_100_step": first_half,
                "last_10_train_mean": {
                    k: float(np.mean([r[k] for r in last]))
                    for k in fields
                    if all(k in r for r in last)
                },
                "last_step": last[-1]["step"],
                "final_train": {k: last[-1][k] for k in fields if k in last[-1]},
            }
    return context


def run(root, device="cuda", runs=RUNS, episodes=20, num_envs=10, max_steps=None):
    root = Path(root)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    rows, groups = [], []
    with evaluation_pool(episodes, num_envs) as pool:
        for run_id, seeds in runs.items():
            for seed in seeds:
                path = root / "checkpoints" / f"{run_id}_{seed}" / "final.pt"
                model, cfg, _ = load_policy(path, device)
                if (cfg["run_id"], cfg["seed"]) != (run_id, seed):
                    raise ValueError(f"Unexpected checkpoint identity in {path}")
                for protocol in PROTOCOLS:
                    for greedy in (True, False):
                        tails = [DecisionTail() for _ in range(episodes)]
                        probe = greedy and protocol == "noop"
                        traces = (
                            [ButtonTrace(WINDOW) for _ in range(episodes)]
                            if probe
                            else []
                        )

                        def record(
                            trial,
                            obs,
                            action,
                            probabilities,
                            info,
                            tails=tails,
                            traces=traces,
                        ):
                            tails[trial].add(obs, action, probabilities, info)
                            if traces:
                                traces[trial].add(obs, action, info)

                        result = evaluate(
                            model,
                            cfg,
                            stage="1-1",
                            protocol=protocol,
                            episodes=episodes,
                            seed=seed + 10000,
                            max_steps=max_steps,
                            pool=pool,
                            greedy=greedy,
                            on_step=record,
                        )
                        records = result["episodes"]
                        for ep, tail in zip(records, tails, strict=True):
                            if ep["death_cause"] == "stuck":
                                ep["tail"] = tail.summary()
                        if probe:
                            paired_replay(
                                pool,
                                {
                                    "stage": "1-1",
                                    "max_noop": PROTOCOLS["noop"][0],
                                    "sticky_prob": 0.0,
                                    "max_stuck_steps": 500,
                                    "reward_mode": cfg["reward_mode"],
                                },
                                records,
                                traces,
                            )
                        row = dict(
                            run_id=run_id,
                            seed=seed,
                            protocol=protocol,
                            decoding=result["decoding"],
                            **summarize(records),
                        )
                        print(json.dumps(row), flush=True)
                        rows.append(dict(row, episodes=records))
            for protocol in PROTOCOLS:
                for decoding in ("greedy", "stochastic"):
                    records = [
                        ep
                        for row in rows
                        if row["run_id"] == run_id
                        and row["protocol"] == protocol
                        and row["decoding"] == decoding
                        for ep in row["episodes"]
                    ]
                    groups.append(
                        dict(
                            run_id=run_id,
                            protocol=protocol,
                            decoding=decoding,
                            **summarize(records),
                        )
                    )
    context = training_context(root)
    if context and max_steps is None:
        with make_vec_env(8, backend="shm", max_noop=30, sticky_prob=0.0) as vec:
            for run_id in ("main_a2c", "main_ppo"):
                for seed in runs.get(run_id, ()):
                    key = f"{run_id}_{seed}"
                    if key in context:
                        model, cfg, _ = load_policy(
                            root / "checkpoints" / key / "final.pt", device
                        )
                        context[key]["gradient_probe"] = gradient_probe(model, cfg, vec)
    data = {
        "method": {
            "stage": "1-1",
            "weights": "final.pt",
            "episodes_per_cell": episodes,
            "max_steps": max_steps,
            "stuck_decisions": 500,
            "tail_decisions": WINDOW,
            "static_stack": "All 4 grayscale 84x84 input frames are byte-identical",
            "button_probe": "For greedy No-op stuck episodes replay the seeded prefix and check the exact stack. Toggle only A at the first decision of the last 64, then replay original commands. same_stack compares the two stacks after that decision. next_y_delta is the height difference in px after the next identical command. max_x_delta compares window maxima. Probes are excluded from evaluation counts.",
            "training_context": "Read-only main_*/events.jsonl. First training step reaching 50 clears in a sliding window of 100 completed training episodes. Last ten and last single logged optimizer metrics. Gradient probe uses eight fresh No-op workers for 64 decisions at final.pt, measuring separate shared encoder norms for actor with entropy and weighted critic before clipping, without parameter updates.",
            "trial_seed": "training seed + 10000 + zero-based episode index",
            "protocols_noop_and_sticky": PROTOCOLS,
            "actions": ACTIONS,
            "device": str(device),
            "num_envs": min(episodes, num_envs),
            "torch": str(torch.__version__),
        },
        "summary": groups,
        "runs": rows,
        "training_context": context,
    }
    output = root / JSON_PATH
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    plot(data, root / FIG_PATH)
    return data


def plot(data, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 7.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.1, 1]},
    )
    colors = ["#b54e32", "#007c7a"]
    rows = data["summary"]
    labels = [
        f"{LABELS[r['run_id']]}\n{r['protocol'].title()}"
        for r in rows
        if r["decoding"] == "greedy"
    ]
    for ax, field, title in zip(
        axes[:, 0],
        ["flag_pct", "stuck_pct"],
        ["a   Flag clears", "b   Stuck terminations"],
        strict=True,
    ):
        pos = np.arange(len(labels))
        for j, mode in enumerate(("greedy", "stochastic")):
            values = [r[field] for r in rows if r["decoding"] == mode]
            bars = ax.bar(
                pos + (j - 0.5) * 0.40,
                values,
                0.38,
                color=colors[j],
                label=mode.title(),
            )
            ax.bar_label(
                bars,
                labels=[f"{v:.1f}".removesuffix(".0") if v else "" for v in values],
                fontsize=8,
                padding=2,
            )
        ax.set_xticks(
            pos, [s.replace("Deterministic", "Det.") for s in labels], fontsize=8
        )
        ax.set(ylim=(0, 117), yticks=range(0, 101, 25), ylabel="Episodes (%)")
        for x in np.arange(2.5, len(labels) - 1, 3):
            ax.axvline(x, lw=0.8, color="#b8c5d0")
        ax.set_title(title, loc="left", weight="bold", pad=10)
    axes[0, 0].legend(
        ncols=2, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.15)
    )
    stuck = [
        (r["run_id"], ep)
        for r in data["runs"]
        if r["decoding"] == "greedy"
        for ep in r["episodes"]
        if ep["death_cause"] == "stuck"
    ]
    ax = axes[0, 1]
    xs = [[ep["terminal_x_pos"] for name, ep in stuck if name == run] for run in LABELS]
    ax.hist(
        xs,
        bins=np.arange(0, 3201, 50),
        stacked=True,
        label=list(LABELS.values()),
        color=["#315891", "#c97e28", "#7654a5"],
    )
    ax.set(
        xlabel="Terminal x (pixels)   ·   50 px bins",
        ylabel="Stuck episodes",
        xlim=(0, 3200),
    )
    ax.set_title(
        "c   Greedy deadlocks across protocols", loc="left", weight="bold", pad=10
    )
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    if stuck:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
        for lo, hi, name in [(405, 760, "Pipes"), (2830, 3050, "Stairs")]:
            ax.axvspan(lo, hi, color="#7188a9", alpha=0.10, zorder=0)
            ax.text(
                (lo + hi) / 2,
                0.95,
                name,
                transform=ax.get_xaxis_transform(),
                color="#3d5067",
                fontsize=10,
                ha="center",
                va="top",
            )
    ax = axes[1, 1]
    common = Counter(ep["terminal_x_pos"] for _, ep in stuck).most_common(5)
    if common:
        matrix = np.array(
            [
                np.mean(
                    [
                        ep["tail"]["mean_probabilities"]
                        for _, ep in stuck
                        if ep["terminal_x_pos"] == x
                    ],
                    axis=0,
                )
                for x, _ in common
            ]
        )
        ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(np.arange(len(ACTIONS)), ACTIONS)
        ax.set_yticks(np.arange(len(common)), [f"x={x}  (n={n})" for x, n in common])
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                color="white" if v > 0.55 else "#14283e",
                ha="center",
                va="center",
                fontsize=9,
            )
    else:
        ax.text(0.5, 0.5, "No greedy stuck episodes", ha="center")
    ax.set_title(
        "d   Mean policy probabilities at frequent stops",
        loc="left",
        weight="bold",
        pad=10,
    )
    ax.set_xlabel(
        f"Last {data['method']['tail_decisions']} decisions per stuck episode"
    )
    for ax in (axes[0, 0], axes[1, 0], axes[0, 1]):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e9ef")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "World 1-1    /    One policy, two decoding rules", fontsize=16, weight="bold"
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot(json.loads((args.root / JSON_PATH).read_text()), args.root / FIG_PATH)
    else:
        run(args.root, args.device, episodes=args.episodes, num_envs=args.num_envs)
