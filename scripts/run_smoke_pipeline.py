#!/usr/bin/env python
"""Exercise the real pipeline with bounded budgets and disposable artifacts."""

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("MPLBACKEND", "Agg")


def smoke_config(config, steps, device):
    """Shrink budgets without dropping the backend or the features under test."""
    c = config.copy()
    backend = "shm" if c["backend"] == "shm" else "dummy"
    if c["run_id"] in {"main_ddqn", "multi_ppo_impala"}:
        backend = "spawn"
    c.update(
        total_steps=steps,
        num_envs=8,
        rollout_steps=8,
        num_epochs=1,
        num_minibatches=2,
        buffer_size=512,
        batch_size=16,
        learning_starts=32,
        env_steps_per_update=32,
        target_update_freq=128,
        exploration_steps=steps,
        max_stuck_steps=24,
        eval_episodes=2 if c["run_id"] == "main_ddqn" else 1,
        eval_max_steps=24,
        eval_interval=steps // 2,
        log_interval=64,
        checkpoint_interval=steps // 2,
        backend=backend,
        device=device,
    )
    return c


def run(root, steps=4096, device="auto"):
    import imageio.v2 as imageio
    import torch
    from PIL import Image

    from scripts import generate_report_assets, generate_videos, plot_curves
    from src.demo import web_demo
    from src.eval.evaluate import evaluate_checkpoint
    from src.training.utils import PROJECT, load_config, train

    if steps < 128 or steps > 8192 or steps % 128:
        raise ValueError("Smoke budget must be a multiple of 128 in [128, 8192].")
    summaries = []
    for cfg_file in sorted((PROJECT / "configs").glob("*.yaml")):
        if cfg_file.stem == "base_env":
            continue
        c = smoke_config(load_config(cfg_file), steps, device)
        started = time.monotonic()
        train(c, root, stop_at=steps // 2)
        result = train(c, root, resume=True)
        assert result["global_step"] == steps
        del result
        directory = root / "checkpoints" / f"{c['run_id']}_{c['seed']}"
        for stem in (
            "milestone_10pct",
            "milestone_30pct",
            "milestone_60pct",
            "latest",
            "best_eval",
            "final",
        ):
            assert (directory / f"{stem}.pt").stat().st_size > 0
        events = root / "outputs" / "runs" / directory.name / "events.jsonl"
        next_device = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        with events.open("a") as out:
            num_rows = 0
            for row in evaluate_checkpoint(
                directory / "final.pt",
                episodes=c["eval_episodes"],
                max_steps=32,
                device=next_device,
            ):
                out.write(
                    json.dumps(
                        dict(
                            row,
                            step=steps,
                            kind="eval",
                            offline=True,
                            wall_seconds=time.monotonic() - started,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                num_rows += 1
        assert num_rows == (24 if len(c["stages"]) > 1 else 3)
        rows = [json.loads(s) for s in events.read_text().splitlines()]
        metric = "td_loss" if c["algo"] in ("dqn", "ddqn", "rainbow") else "policy_loss"
        assert any(metric in row for row in rows), (
            f"No optimizer step in {directory.name}"
        )
        if c.get("curiosity_type") == "rnd":
            assert any("rnd/predictor_loss" in row for row in rows)
            assert any(row.get("rnd/intrinsic_reward_mean", 0) > 0 for row in rows)
            assert all(
                row["episode_metrics"]["extrinsic_return"] == 0
                for row in rows
                if row["kind"] == "episode"
            )
        if c.get("action_conditioning") or c["stage_strategy"] == "adaptive_plr":
            state = torch.load(
                directory / "latest.pt", map_location="cpu", weights_only=False
            )
            if c.get("action_conditioning"):
                assert state["prev_actions"].shape == (c["num_envs"],)
            if c["stage_strategy"] == "adaptive_plr":
                assert all(
                    len(slot["difficulty"]) == len(c["stages"])
                    for slot in state["environment"]
                )
            del state
        if c.get("icm"):
            assert any("icm/forward_loss" in row for row in rows)
            assert all(
                row["icm/intrinsic_reward_max"] >= row["icm/intrinsic_reward_mean"]
                for row in rows
                if "icm/intrinsic_reward_mean" in row
            )
        summaries.append(
            {
                "run_id": c["run_id"],
                "steps": steps,
                "offline_rows": num_rows,
                "seconds": round(time.monotonic() - started, 2),
            }
        )
        print(json.dumps(summaries[-1]), flush=True)
        gc.collect()
    plot_curves.generate(root, max_steps=32)
    generate_videos.generate(root, max_steps=32)
    generate_report_assets.generate(root)
    figures = sorted((root / "report" / "figures").glob("*.png"))
    assert len(figures) == 9
    for figure in figures:
        with Image.open(figure) as im:
            assert im.info["dpi"][0] >= 299
            im.verify()
    gifs = list((root / "report" / "gifs").glob("*.gif"))
    videos = list((root / "outputs" / "videos").glob("*.mp4"))
    assert len(gifs) >= 4 and all(0 < p.stat().st_size < 5_000_000 for p in gifs)
    assert len(videos) == 4
    for path in videos:
        with imageio.get_reader(path) as reader:
            assert reader.get_data(0).shape[0] >= 720 and reader.count_frames() > 1
    for path in gifs:
        with Image.open(path) as im:
            assert im.n_frames > 1
    assert web_demo.build_demo(root).config["components"]
    for name in (
        "benchmark_summary.json",
        "FINAL_METRICS_REPORT.md",
        "CODE_ALGORITHM_MAP.md",
    ):
        assert (root / "outputs" / name).stat().st_size > 0
    print(
        f"{len(summaries)} resumed training runs, {len(figures)} PNG, {len(gifs)} GIF, "
        f"{len(videos)} MP4; Gradio interface built; "
        f"CUDA peak {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rl-mario-smoke-") as directory:
        run(Path(directory), args.steps, args.device)
    print("Temporary smoke artifacts removed.")
