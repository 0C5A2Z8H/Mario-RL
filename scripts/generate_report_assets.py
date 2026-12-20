"""Build an AST-verified formula map and reports from observed evaluation results."""

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = Path(__file__).resolve().parents[1]
FORMULAS = [
    (
        "Action actually executed",
        "envs/wrappers",
        "StickyActionWrapper.step",
        "aᵉₜ = aᵉₜ₋₁ with probability p, otherwise aₜ",
    ),
    (
        "Packed NES frame pooling",
        "envs/wrappers",
        "SkipFrameWrapper._keep",
        "pool = max(frameₖ₋₁, frameₖ) over the last two actual frames",
    ),
    (
        "Frame-skip raw reward",
        "envs/wrappers",
        "SkipFrameWrapper.step",
        "Σ clip(Δx − Δclock − 15 death, −15, 15)",
    ),
    (
        "Extrinsic reward modes",
        "envs/wrappers",
        "MarioRewardWrapper.step",
        "shaped = clip((Δx − 0.1 Δclock + 50 flag − 15 death + 0.02 Δscore)/10, −5, 10), sparse = 5 flag − 1.5 death, pure = 0",
    ),
    (
        "NatureCNN",
        "models/cnn",
        "NatureCNN.__init__",
        "4 × 84² → 64 × 7² → 512",
    ),
    (
        "IMPALA-ResNet",
        "models/cnn",
        "ImpalaResNet.__init__",
        "4 × 84² → 32 × 11² → 512, residual block x + F(x)",
    ),
    (
        "PrevAction conditioning",
        "models/actor_critic",
        "ActorCriticNet.features",
        "h = concat(encoder(oₜ), one_hot(aᵉₜ₋₁)), reset → 0",
    ),
    (
        "Shared Actor-Critic",
        "models/actor_critic",
        "ActorCriticNet.forward",
        "logits = Wπ h + bπ, V = Wᵥ h + bᵥ",
    ),
    (
        "Categorical policy",
        "models/actor_critic",
        "ActorCriticNet.get_action_and_value",
        "π = softmax(logits), a ∼ π(·∣s)",
    ),
    (
        "Bellman / Double target",
        "agents/dqn",
        "td_targets",
        "y = R + γⁿ Q_target(s′, argmax Q_online(s′, ·))",
    ),
    (
        "DQN interaction and replay",
        "training/train_dqn",
        "DQNTrainer.advance",
        "ε-greedy action, n-step insertion, TD priority update and periodic target sync",
    ),
    (
        "Replay frame ownership",
        "buffers/replay_buffer",
        "ReplayBuffer._intern",
        "Share a frame only after byte equality, retain per-frame reference counts",
    ),
    ("Dueling Q", "models/q_network", "DuelingQNetwork.forward", "Q = V + A − meanₐ A"),
    (
        "N-step boundaries",
        "buffers/replay_buffer",
        "NStepAccumulator.add",
        "R = Σ γᵏ rₜ₊ₖ, bootstrap = γⁿ (1 − terminated)",
    ),
    (
        "SumTree priority search",
        "buffers/replay_buffer",
        "SumTree.find_many",
        "P(i) = pᵢ / Σ pⱼ",
    ),
    (
        "PER importance weights",
        "buffers/replay_buffer",
        "PrioritizedReplayBuffer.sample",
        "wᵢ ∝ (N P(i))⁻ᵝ",
    ),
    (
        "Single-Pass GAE collection",
        "training/train_onpolicy",
        "PolicyTrainer.collect",
        "T policy batches + 1 final bootstrap + timeout rows only",
    ),
    (
        "Timeout values",
        "training/train_onpolicy",
        "PolicyTrainer._bootstrap",
        "V(terminal_obs, aᵉₜ) for truncated and not terminated",
    ),
    (
        "CUDA sparse timeout features",
        "models/cnn",
        "VisualEncoder._timeout_features",
        "convolve timeout frames, pad spatial features to the rollout width before projection",
    ),
    (
        "Timeout value readout",
        "models/actor_critic",
        "ActorCriticNet.get_value",
        "V = critic(h)[:k] for k timeout slots, with the original dense reduction width",
    ),
    (
        "Single-Pass GAE value reuse",
        "buffers/rollout_buffer",
        "RolloutBuffer.finish",
        "V′ₜ ← Vₜ₊₁ inside each episode, keep explicit timeout and tail values",
    ),
    (
        "GAE",
        "buffers/rollout_buffer",
        "compute_gae",
        "Aₜ = δₜ + γλ (1 − episode_end) Aₜ₊₁",
    ),
    ("A2C loss", "agents/a2c", "a2c_update", "L = −E[log π(a∣s) A] + cᵥ Lᵥ − cₕ H"),
    (
        "PPO policy and value clipping",
        "agents/ppo",
        "ppo_objective",
        "Lπ = −E[min(ρ A, clip(ρ, 1−ε, 1+ε) A)]",
    ),
    (
        "PPO epochs and auxiliary updates",
        "agents/ppo",
        "ppo_update",
        "L = Lπ + cᵥ Lᵥ − cₕ H, optional separate ICM or RND optimizer",
    ),
    (
        "ICM inverse / forward dynamics",
        "models/icm",
        "ICMModule.forward",
        "rᵢ = η ‖f(φ(s),a) − φ(s′)‖² / 2",
    ),
    (
        "ICM auxiliary objective",
        "models/icm",
        "ICMModule.loss",
        "L = (1−β) CE(a, â) + β L_forward",
    ),
    ("Grad-CAM", "analysis/saliency", "grad_cam", "Lᵃ = ReLU(Σₖ meanᵢⱼ(∂yᵃ/∂Aᵏᵢⱼ) Aᵏ)"),
    (
        "RandomShiftAug",
        "models/augmentation",
        "RandomShiftAug.forward",
        "o′[c,y,x] = o[c,clamp(y+u),clamp(x+v)], u,v ∼ Unif{−p,…,p}",
    ),
    (
        "PLR-lite score",
        "envs/compat",
        "MultiStageMarioEnv._update_difficulty",
        "dⱼ ← 0.8 dⱼ + 0.1 (1 − clear + 1 − progress)",
    ),
    (
        "Adaptive stage sampling",
        "envs/compat",
        "MultiStageMarioEnv.stage_probabilities",
        "pⱼ = 0.8 dⱼ / Σ d + 0.2 / K",
    ),
    (
        "RNDModule novelty",
        "models/rnd",
        "RNDModule.forward",
        "rᵢ = mean[(predictor(z′) − sg(target(z′)))²] / 2",
    ),
    (
        "RND observation statistics",
        "models/rnd",
        "RNDModule.update_observation_stats",
        "μ′ = μ + w Δ, σ′² = (1−w)σ² + w σ²_batch + w(1−w)Δ²",
    ),
    (
        "Intrinsic reward scaling",
        "models/icm",
        "IntrinsicRewardNormalizer.update",
        "Gₜ = γ Gₜ₋₁ + rᵢ, reward = rᵢ / √(Var(G) + ε)",
    ),
    (
        "Precision and compilation",
        "training/acceleration",
        "configure_acceleration",
        "deterministic = ¬(amp_bf16 ∨ compile_model)",
    ),
    (
        "Shared memory pixel dispatch",
        "envs/vec_env",
        "_publish",
        "frames[bank, slot] ← observation before ACK",
    ),
    (
        "SharedMemoryVecEnv",
        "envs/vec_env",
        "SharedMemoryVecEnv._receive",
        "view = shared[bank, :, :, :, :], metadata via Pipe",
    ),
    (
        "SHM ownership",
        "envs/vec_env",
        "SharedMemoryVecEnv._attach",
        "3 live batches + 1 scratch batch + 1 terminal batch",
    ),
    (
        "Checkpoint lifecycle",
        "training/utils",
        "_run",
        "latest = policy + training state + environment + RNG + step",
    ),
    (
        "Adaptive environment restore",
        "envs/compat",
        "MultiStageMarioEnv.load_state_dict",
        "replay(seed, actions), then restore d without counting terminal actions twice",
    ),
    (
        "Seeded action decoding",
        "eval/evaluate",
        "_select_action",
        "argmax z or Multinomial(softmax(z), 1) with a per-trial generator",
    ),
    (
        "Executed action in batched evaluation",
        "eval/evaluate",
        "_batched_trials",
        "trial_seed = evaluation seed + trial index, independent of slot",
    ),
    (
        "Spawn vector sampler",
        "envs/vec_env",
        "SubprocVecEnv.__init__",
        "N independent environments, Δsteps = N per vector tick",
    ),
    (
        "Auto-reset terminal observation",
        "envs/vec_env",
        "_transition",
        "Vbootstrap = (1−terminated) V(terminal_obs)",
    ),
    (
        "Deadlock profile",
        "scripts/diagnose_decoding_deadlock",
        "DecisionTail.summary",
        "mean π and A-button occupancy over the last 64 decisions",
    ),
    (
        "Paired A-button intervention",
        "scripts/decoding_probes",
        "paired_replay",
        "toggle A once at T−64, compare oₜ₊₁, Δyₜ₊₂ and Δmax x",
    ),
    (
        "Frozen encoder gradient probe",
        "scripts/decoding_probes",
        "gradient_probe",
        "gπ = ∇(Lπ − cₕH), gᵥ = ∇(cᵥLᵥ) before clipping",
    ),
    (
        "End-to-end PPO timing",
        "scripts/benchmark_optimizations",
        "timed_iteration",
        "wall time = collection + GAE + all PPO minibatches, CUDA synchronized",
    ),
    (
        "Aggregate throughput and memory",
        "scripts/benchmark_optimizations",
        "aggregate",
        "rate = Σ decisions / Σ seconds, peak = max allocated MiB after warmup",
    ),
]


def formula_map(root):
    directory = Path(root) / "outputs"
    directory.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Code and algorithm map",
        "",
        "| Concept | Formula | Symbol | Source lines |",
        "|---|---|---|---|",
    ]
    for label, module, symbol, formula in FORMULAS:
        rel = Path(module + ".py")
        if rel.parts[0] != "scripts":
            rel = Path("src") / rel
        node = ast.parse((SOURCE / rel).read_text())
        for name in symbol.split("."):
            node = next(n for n in node.body if getattr(n, "name", None) == name)
        lines.append(
            f"| {label} | {formula} | `{symbol}` | [{rel}:{node.lineno}–{node.end_lineno}]"
            f"(../{rel}#L{node.lineno}-L{node.end_lineno}) |"
        )
    path = directory / "CODE_ALGORITHM_MAP.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def stats_table(data, groups, columns):
    """Aggregate independent seeds equally, report sample SD only when estimable."""
    lines = [
        "| " + " | ".join([*groups, "Seeds", *columns]) + " |",
        "|" + "---|" * (len(groups) + 1 + len(columns)),
    ]
    for group, rows in data.groupby(groups, sort=True):
        group = group if isinstance(group, tuple) else (group,)
        cells = [str(value) for value in group] + [str(rows.seed.nunique())]
        for column in columns:
            values = rows.groupby("seed")[column].mean().dropna()
            text = "—"
            if len(values):
                text = f"{values.mean():.2f}"
                if len(values) > 1:
                    text += f" ± {values.std(ddof=1):.2f}"
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generate(root=Path(".")):
    import numpy as np

    from scripts.count_params import measure_models
    from src.envs.factory import TEST_STAGES
    from src.eval.artifacts import CURIOSITY, DQN, MAIN, MULTI, final_evals, logs

    root = Path(root)
    formula_map(root)
    output = root / "outputs"
    data = logs(root)
    scores = final_evals(data).copy()
    scores["flag_pct"] = scores.flag_clear_rate * 100
    clock_rows = data[~data.offline.eq(True)]
    clocks = clock_rows.groupby(["run_id", "seed"]).wall_seconds.max().div(3600)
    scores = scores.join(clocks.rename("hours"), on=["run_id", "seed"])
    train = data[data.kind == "train"].sort_values("step")
    accuracy = (
        train.dropna(subset=["icm/inverse_acc"])
        .groupby(["run_id", "seed"])["icm/inverse_acc"]
        .last()
    )
    scores = scores.join(accuracy.rename("inverse_acc"), on=["run_id", "seed"])
    scores["q_gap"] = scores.predicted_mean_q - scores.empirical_mc_return
    multi = scores[scores.run_id.isin(MULTI)].copy()
    multi["split"] = np.where(multi.stage.isin(TEST_STAGES), "Zero-shot", "Seen")
    probe_path = output / "throughput_probe.json"
    if not probe_path.exists():
        probe_path = SOURCE / "outputs/throughput_probe.json"
    probe = json.loads(probe_path.read_text()) if probe_path.exists() else {}
    model_path = output / "model_parameters.json"
    if not model_path.exists():
        model_path = SOURCE / "outputs/model_parameters.json"
    params = (
        json.loads(model_path.read_text())
        if model_path.exists()
        else measure_models("cpu", batch_size=1, repeats=1)
    )
    sections = [
        "# Mario RL evaluation",
        "## Models and compute",
        "| Model | Parameters | Module counts and shares |",
        "|---|---:|---|",
    ]
    for entry in params["models"]:
        parts = ", ".join(
            f"{k} {v['parameters']:,} ({v['percent']:.1f}%)"
            for k, v in entry["modules"].items()
        )
        sections.append(f"| {entry['model']} | {entry['parameters']:,} | {parts} |")
    sections.extend(
        [
            f"Accumulated run time across all seeds: {clocks.sum():.3f} hours.",
            "Measured throughput and memory (probe JSON)",
            "```json",
            json.dumps(probe, ensure_ascii=False, indent=2),
            "```",
        ]
    )
    task_cols = [
        "flag_pct",
        "max_x_pos",
        "stage_progress_pct",
        "raw_return",
        "cleared_steps",
        "score",
        "hours",
    ]
    sections.extend(
        [
            "## World 1-1 main comparison",
            stats_table(
                scores[scores.run_id.isin(MAIN) & (scores.stage == "1-1")],
                ["run_id", "protocol"],
                task_cols,
            ),
        ]
    )
    for name, ids, cols in [
        (
            "Q estimates and returns",
            DQN,
            ["predicted_mean_q", "empirical_mc_return", "q_gap"],
        ),
        ("Reward shaping", ["main_ppo", "diag_ppo_raw_rew"], task_cols),
        ("Start randomization", ["main_ppo", "diag_ppo_fixed"], task_cols),
        (
            "Curiosity",
            CURIOSITY,
            ["flag_pct", "max_x_pos", "stage_progress_pct", "inverse_acc"],
        ),
    ]:
        sections += [
            "## " + name,
            stats_table(scores[scores.run_id.isin(ids)], ["run_id", "protocol"], cols),
        ]
    for axis in ["stage", "split"]:
        sections.extend(
            [
                f"## Multi-stage comparison by {axis}",
                stats_table(
                    multi[multi.protocol.isin(["noop", "sticky"])],
                    ["run_id", "protocol", axis],
                    ["flag_pct", "stage_progress_pct"],
                ),
            ]
        )
    failures = {}
    for name, rows in scores.groupby("run_id"):
        endings, locations = Counter(), Counter()
        for episodes in rows.episodes:
            for ep in episodes:
                endings[ep["death_cause"]] += 1
                if ep["death_cause"] == "died":
                    lo = 100 * (ep["terminal_x_pos"] // 100)
                    locations[f"{lo}–{lo + 99}"] += 1
        counts = sum(endings.values())
        failures[name] = {
            "cause_counts": dict(endings),
            "cause_fraction": {k: v / counts for k, v in endings.items()},
            "death_bins_100px": dict(locations.most_common(3)),
        }
    sections += [
        "## Failure analysis",
        "| Run | Ending causes | Most common death locations (100 px) |",
        "|---|---|---|",
    ]
    for name, row in failures.items():
        causes = ", ".join(f"{k} {v:.1%}" for k, v in row["cause_fraction"].items())
        bins = ", ".join(f"{k}: {v}" for k, v in row["death_bins_100px"].items())
        sections.append(f"| {name} | {causes} | {bins or '—'} |")
    # Add paragraph spacing without splitting Markdown tables into separate blocks.
    report = ""
    for item in sections:
        contiguous = item.startswith("|") and report.rstrip().split("\n")[
            -1
        ].startswith("|")
        report += ("\n" if contiguous else "\n\n") + item
    (output / "FINAL_METRICS_REPORT.md").write_text(
        report.strip() + "\n", encoding="utf-8"
    )
    summary = {
        "total_run_hours": float(clocks.sum()),
        "throughput": probe,
        "models": params["models"],
        "evaluations": json.loads(
            scores.drop(columns=["episodes"]).to_json(orient="records")
        ),
        "failures": failures,
    }
    (output / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--map-only", action="store_true")
    args = parser.parse_args()
    (formula_map if args.map_only else generate)(args.root)
