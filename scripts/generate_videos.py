"""Render four showcase videos and size-limited GIF excerpts from real checkpoints."""

import argparse
import sys
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.artifacts import LABELS, MAIN, checkpoint
from src.eval.evaluate import Q_ALGOS, episode, load_policy
from src.eval.video_recorder import HUD, compose_grid, encode, mp4_writer


def segment(root, temp, run_id, stage, filename="final.pt", max_steps=None):
    model, config, icm = load_policy(checkpoint(root, run_id, filename))
    name = LABELS[run_id]
    if filename.startswith("milestone"):
        name += " " + filename.split("_")[1].replace("pct.pt", "%")
    output = temp / f"{run_id}_{filename}_{stage}.mp4"
    # For the world showcase prefer a cleared take, falling back to the farthest run.
    takes = 5 if run_id == "multi_ppo_impala" and max_steps is None else 1
    best_score, best_path = (-1, -1), None
    for take in range(takes):
        candidate = output.with_stem(f"{output.stem}_take{take}")
        panel = HUD(name, stage, q_values=config["algo"] in Q_ALGOS)
        with mp4_writer(candidate) as writer:
            metrics, _, _ = episode(
                model,
                config,
                stage,
                seed=42 + take,
                max_noop=30,
                sticky_prob=0.0,
                max_steps=max_steps,
                icm=icm,
                on_decision=lambda d, hud=panel: writer.append_data(hud.render(d)),
            )
        score = (metrics["flag_get"], metrics["max_x_pos"])
        if score > best_score:
            best_score, best_path = score, candidate
        if metrics["flag_get"]:
            break
    return best_path


def generate(root=Path("."), max_steps=None):
    root = Path(root)
    videos, gifs = root / "outputs/videos", root / "report/gifs"
    with TemporaryDirectory(prefix="mario-segments-") as work:
        temp = Path(work)

        def write(name, paths, grid=False):
            with ExitStack() as stack:
                clips = [
                    stack.enter_context(
                        imageio.get_reader(p, output_params=["-threads", "1"])
                    )
                    for p in paths
                ]
                frames = compose_grid(clips) if grid else chain.from_iterable(clips)
                encode(frames, videos / f"{name}.mp4", gifs / f"{name}.gif", height=720)

        progress = [
            segment(root, temp, "main_ppo", "1-1", file, max_steps)
            for file in (
                "milestone_10pct.pt",
                "milestone_30pct.pt",
                "milestone_60pct.pt",
                "final.pt",
            )
        ]
        write("progression_ppo_1_1", progress, grid=True)
        comparisons = [
            segment(root, temp, name, "1-1", max_steps=max_steps) for name in MAIN
        ]
        write("compare_4algos_1_1", comparisons, grid=True)
        write(
            "pure_curiosity_icm_1_1",
            [segment(root, temp, "diag_icm_pure", "1-1", max_steps=max_steps)],
        )
        stages = ["1-1", "1-2", "1-3", "1-4", "2-3", "8-1"]
        write(
            "multistage_world1_showcase",
            [
                segment(root, temp, "multi_ppo_impala", stage, max_steps=max_steps)
                for stage in stages
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--max-steps", type=int)
    args = p.parse_args()
    generate(args.root, args.max_steps)
