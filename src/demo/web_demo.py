"""Headless, local Gradio replay of a chosen trained policy."""

import argparse
import os
from pathlib import Path
from tempfile import mkstemp

import gradio as gr
from matplotlib.figure import Figure

from src.analysis.saliency import grad_cam, render_cam
from src.envs.factory import ALL_STAGES
from src.eval.evaluate import Q_ALGOS, episode, load_policy
from src.eval.video_recorder import HUD, mp4_writer


def build_demo(root=Path(".")):
    root = Path(root).resolve()
    weights = sorted(
        str(p.relative_to(root))
        for p in (root / "checkpoints").rglob("*.pt")
        if p.name != "latest.pt"
    )

    def replay(weight, stage, noop, sticky, decoding, with_hud, with_cam, seed):
        if weight not in weights:
            raise gr.Error("Select a checkpoint from the local experiment directory.")
        model, config, icm = load_policy(root / weight)
        greedy = (
            True
            if decoding == "Greedy argmax"
            else (False if decoding == "Stochastic π(a|s)" else None)
        )
        panel = HUD(config["run_id"], stage, config["algo"] in Q_ALGOS)
        directory = root / "outputs/videos"
        directory.mkdir(parents=True, exist_ok=True)
        fd, path = mkstemp(prefix="demo-", suffix=".mp4", dir=directory)
        os.close(fd)
        try:
            with mp4_writer(path, height=720) as writer:

                def frame(decision):
                    rgb = decision.frame
                    if with_cam:
                        _, rgb = render_cam(
                            rgb,
                            grad_cam(
                                model,
                                decision.obs,
                                decision.action,
                                decision.prev_action,
                            ),
                        )
                    writer.append_data(panel.render(decision, rgb) if with_hud else rgb)

                metrics, values, _ = episode(
                    model,
                    config,
                    stage,
                    seed=int(seed),
                    max_noop=30 if noop else 0,
                    sticky_prob=float(sticky),
                    on_decision=frame,
                    icm=icm,
                    greedy=greedy,
                )
        except Exception:
            Path(path).unlink(missing_ok=True)
            raise
        fig = Figure(figsize=(7, 2.5), layout="constrained")
        ax = fig.subplots()
        ax.plot(values)
        ax.set(
            ylabel="max Q" if config["algo"] in Q_ALGOS else "V(s)",
            xlabel="Decision step",
        )
        return path, metrics, fig

    with gr.Blocks(title="Super Mario Bros RL") as app:
        gr.Markdown("# Super Mario Bros RL")
        with gr.Row():
            weight = gr.Dropdown(
                choices=weights,
                value=weights[0] if weights else None,
                label="Algorithm / checkpoint",
            )
            stage = gr.Dropdown(choices=list(ALL_STAGES), value="1-1", label="Stage")
            seed = gr.Number(value=42, precision=0, label="Seed")
        with gr.Row():
            noop = gr.Checkbox(value=True, label="Random no-op (0–30)")
            sticky = gr.Slider(
                0, 0.25, value=0, step=0.01, label="Sticky action probability"
            )
            decoding = gr.Dropdown(
                choices=["Auto", "Stochastic π(a|s)", "Greedy argmax"],
                value="Auto",
                label="Action decoding",
            )
            hud = gr.Checkbox(value=True, label="HUD")
            cam = gr.Checkbox(value=False, label="Grad-CAM")
        run = gr.Button("Run episode", interactive=bool(weights))
        video = gr.Video(label="Episode")
        metrics = gr.JSON(label="Episode metrics")
        values = gr.Plot(label="Value trajectory")
        run.click(
            replay,
            [weight, stage, noop, sticky, decoding, hud, cam, seed],
            [video, metrics, values],
        )
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    build_demo(args.root).launch(
        server_name="127.0.0.1", server_port=args.port, share=False
    )
