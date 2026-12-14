"""Reproduce all nine 300-DPI figures from JSONL telemetry and local policies."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.saliency import showcase
from src.analysis.value_timeline import Timeline
from src.envs.factory import ALL_STAGES, TRAIN_STAGES
from src.eval.artifacts import (
    CURIOSITY,
    DQN,
    LABELS,
    MAIN,
    MULTI,
    checkpoint,
    final_evals,
    logs,
)
from src.eval.evaluate import PROTOCOLS, episode, load_policy


def curves(axis, data, runs, key, ylabel, clock=False, window=1, label=None, style=None):
    """First average repeat records within a seed, then aggregate equally across seeds."""
    if window < 1:
        raise ValueError("train smoothing window must be positive")
    fmt = style or ("-" if window > 1 else ".-")
    for name in runs:
        samples = data[data.run_id == name].dropna(subset=[key])
        if samples.empty:
            continue
        singles = samples.groupby(["step", "seed"])[[key, "wall_seconds"]].mean()
        if window > 1:
            singles[key] = singles.groupby(level="seed")[key].transform(
                lambda points: points.rolling(window, min_periods=1).mean()
            )
        grouped = singles.groupby(level="step")
        mean = grouped[key].mean()
        x = (
            grouped.wall_seconds.mean().to_numpy() / 3600
            if clock
            else mean.index.to_numpy()
        )
        (line,) = axis.plot(
            x, mean, fmt, linewidth=1.15, markersize=3, label=label or LABELS[name]
        )
        sigma = grouped[key].std()
        if sigma.notna().any():
            axis.fill_between(
                x,
                (mean - sigma).to_numpy(),
                (mean + sigma).to_numpy(),
                color=line.get_color(),
                alpha=0.16,
            )
    axis.set_xlabel("Wall-clock hours" if clock else "Env steps")
    axis.set_ylabel(ylabel if window == 1 else f"{ylabel} ({window}-point mean)")
    if axis.lines:
        axis.legend(fontsize=7)
    axis.grid(alpha=0.18)


def q_diagnostics(online, train, train_window):
    """Compare Q and MC on the same No-op evaluation trajectories for each model."""
    fig = plt.figure(figsize=(12, 6.5))
    grid = fig.add_gridspec(2, 6)
    shared = None
    for i, run in enumerate(DQN):
        ax = fig.add_subplot(grid[0, 2 * i : 2 * i + 2], sharey=shared)
        shared = shared or ax
        curves(
            ax,
            online,
            [run],
            "predicted_mean_q",
            "Discounted return",
            label="Predicted max Q",
            style=".-",
        )
        curves(
            ax,
            online,
            [run],
            "empirical_mc_return",
            "Discounted return",
            label="Empirical MC",
            style=".--",
        )
        ax.set_title(LABELS[run])
    ax = fig.add_subplot(grid[1, :3])
    paired = online.assign(q_bias=online.predicted_mean_q - online.empirical_mc_return)
    curves(ax, paired, DQN, "q_bias", "Predicted Q − empirical MC")
    ax.axhline(0, color="grey", lw=0.8, linestyle="--")
    curves(
        fig.add_subplot(grid[1, 3:]),
        train,
        DQN,
        "td_loss",
        "TD loss",
        window=train_window,
    )
    return fig


def saliency_rows(root, max_steps):
    """Select an observed decision nearest each landmark, including early failed runs."""
    rows = []
    # First Goomba, mid-course platforms and the final castle bridge approach.
    for run in MULTI:
        model, cfg, _ = load_policy(checkpoint(root, run))
        for stage, landmark in (("1-1", 480), ("1-3", 1200), ("1-4", 2100)):
            nearest = None

            def remember(decision, landmark=landmark):
                nonlocal nearest
                if nearest is None or abs(decision.x_pos - landmark) < abs(
                    nearest.x_pos - landmark
                ):
                    nearest = decision

            episode(
                model,
                cfg,
                stage,
                seed=42,
                max_noop=30,
                sticky_prob=0,
                max_steps=max_steps,
                on_decision=remember,
            )
            rows.append(
                (f"{LABELS[run]} · {stage} · x={nearest.x_pos}", model, nearest)
            )
    return rows


def heatmap(axis, grid, labels, xlabels, title, maximum=None):
    im = axis.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=maximum)
    axis.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        xticks=range(len(xlabels)),
        xticklabels=xlabels,
        title=title,
    )
    for tick in axis.get_xticklabels():
        tick.set_rotation(35)
    arr = np.asarray(grid, dtype=float)
    vmax = float(maximum) if maximum is not None else max(float(np.nanmax(arr)), 1e-8)
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            val = arr[r, c]
            txt = f"{val * 100:.0f}%" if vmax <= 1.01 else f"{val:.0f}%"
            color = "black" if val > 0.58 * vmax else "white"
            axis.text(c, r, txt, ha="center", va="center", color=color, fontsize=7)
    axis.figure.colorbar(im, ax=axis, shrink=0.85)


def terminal_distribution(axis, data):
    labels, values = [], []
    bins = np.linspace(0, 3300, 67)
    for run in ("main_ppo", "diag_ppo_raw_rew"):
        rows = data[(data.run_id == run) & (data.kind == "episode")]
        events = [
            (r.step, r.episode_metrics)
            for r in rows.itertuples()
            if isinstance(r.episode_metrics, dict)
        ]
        if not events:
            rows = data[(data.run_id == run) & (data.kind == "eval")]
            events = [
                (r.step, m)
                for r in rows.itertuples()
                for m in r.episodes
                if isinstance(m, dict)
            ]
        if not events:
            raise ValueError(f"No recorded episode endings for {run}")
        final_step = data[data.run_id == run].step.max()
        for idx, phase in enumerate(("early", "middle", "late")):
            positions = [
                m["terminal_x_pos"]
                for step, m in events
                if min(2, int(3 * step / max(final_step, 1))) == idx
                and not m["flag_get"]
            ]
            hist = np.histogram(positions, bins=bins)[0].astype(float)
            total = hist.sum()
            values.append(100.0 * hist / total if total > 0 else hist)
            labels.append(f"{LABELS[run]} · {phase} (n={int(total):,})")
    im = axis.imshow(values, extent=(0, 3300, 5.5, -0.5), aspect="auto", cmap="magma")
    axis.set_yticks(range(len(labels)), labels)
    axis.set(xlabel="World 1-1 terminal x (px)")
    axis.set_title(
        "Row-normalized failure location density by training third", pad=22
    )
    for x, name in [
        (480, "Goomba"),
        (1100, "Pipes"),
        (2200, "Pit"),
        (2800, "Stairs"),
        (3161, "Flag"),
    ]:
        axis.axvline(x, color="#77d6cb", lw=0.9, alpha=0.85)
        axis.text(x, -0.62, name, fontsize=8, ha="center", va="bottom", color="#1f6f68")
    axis.figure.colorbar(im, ax=axis, label="Row failure share (%)")


def generate(root=Path("."), max_steps=None, train_window=10):
    root = Path(root)
    directory = root / "report/figures"
    directory.mkdir(parents=True, exist_ok=True)
    data = logs(root)
    final = final_evals(data)
    online = data[
        (data.kind == "eval")
        & (data.stage == "1-1")
        & (data.protocol == "noop")
        & ~data.offline.eq(True)
    ]
    if online.empty:
        raise ValueError("Online No-op evaluations are required for learning curves")
    train = data[data.kind == "train"]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / name, dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(10, 8))
    for pair, (key, label) in zip(
        axes,
        [
            ("flag_clear_rate", "Clear rate"),
            ("max_x_pos", "Max x (px)"),
            ("raw_return", "Raw return"),
        ],
    ):
        for clock, ax in enumerate(pair):
            curves(ax, online, MAIN, key, label, clock=bool(clock))
    save(fig, "01_main_1_1_comparison.png")

    save(q_diagnostics(online, train, train_window), "02_diag_dqn_overestimation.png")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, key in zip(
        axes.flat, ["entropy", "explained_variance", "approx_kl", "clip_fraction"]
    ):
        curves(
            ax,
            train,
            MAIN[2:],
            key,
            key.replace("_", " ").capitalize(),
            window=train_window,
        )
    save(fig, "03_diag_onpolicy_stability.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    terminal_distribution(ax, data)
    save(fig, "04_world_1_1_death_heatmap.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, ymax in zip(
        axes, ["flag_clear_rate", "stage_progress_pct"], [1.05, 114]
    ):
        sample = final[
            (final.stage == "1-1") & final.run_id.isin(["diag_ppo_fixed", "main_ppo"])
        ]
        stats = sample.pivot_table(index="protocol", columns="run_id", values=key)
        stats = stats.reindex(PROTOCOLS)
        stats.rename(columns=LABELS).plot.bar(ax=ax, rot=0)
        ax.set(ylabel=key.replace("_", " "), xlabel="Evaluation protocol", ylim=(0, ymax))
        ax.legend(title="Training start", loc="upper right", fontsize=8)
    save(fig, "05_ablation_antimemorization.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key in zip(
        axes, ["max_x_pos", "icm/intrinsic_reward_mean", "icm/inverse_acc"]
    ):
        curves(
            ax,
            online if key == "max_x_pos" else train,
            CURIOSITY,
            key,
            key.rsplit("/", 1)[-1],
            window=1 if key == "max_x_pos" else train_window,
        )
        if key == "icm/intrinsic_reward_mean":
            ax.set_yscale("log")
    save(fig, "06_ablation_icm_curiosity.png")

    fig, axes = plt.subplots(2, 2, figsize=(13, 6))
    for axs, protocol in zip(axes, ["noop", "sticky"]):
        subset = final[(final.protocol == protocol) & final.run_id.isin(MULTI)]
        for ax, key in zip(axs, ["flag_clear_rate", "stage_progress_pct"]):
            stats = subset.pivot_table(index="run_id", columns="stage", values=key)
            matrix = stats.reindex(index=MULTI, columns=ALL_STAGES)
            if matrix.isna().any().any():
                raise ValueError(
                    f"Incomplete {protocol} generalization matrix for {key}"
                )
            heatmap(
                ax,
                matrix,
                [LABELS[r] for r in MULTI],
                ALL_STAGES,
                f"{protocol} · {key}",
                1 if key == "flag_clear_rate" else 100,
            )
            ax.axvline(len(TRAIN_STAGES) - 0.5, color="white", lw=2)
            ax.set_xlabel("Seen stages   |   Held-out stages")
    save(fig, "07_multistage_generalization_matrix.png")

    model, cfg, _ = load_policy(checkpoint(root, "main_ppo"))
    trials = []
    for seed in range(1 if max_steps is not None else 5):
        trace = Timeline()
        metrics, _, _ = episode(
            model,
            cfg,
            "1-1",
            seed=seed,
            max_noop=30,
            sticky_prob=0,
            max_steps=max_steps,
            on_decision=trace.add,
        )
        trials.append((metrics, trace))
        if metrics["flag_get"]:
            break
    metrics, trace = max(
        trials, key=lambda item: (item[0]["flag_get"], item[0]["max_x_pos"])
    )
    trace.plot(
        directory / "08_policy_value_timeline.png",
        f"PPO · World 1-1 · {metrics['death_cause']}",
    )

    showcase(
        saliency_rows(root, max_steps), directory / "09_gradcam_saliency_showcase.png"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--train-window", type=int, default=10, help="trailing logged updates per seed"
    )
    args = parser.parse_args()
    generate(args.root, args.max_steps, args.train_window)
