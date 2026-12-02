"""Headless RGB encoding and synchronized comparison layouts."""

from collections import deque
from itertools import zip_longest
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image

ACTIONS = ("NOOP", "right", "right+A", "right+B", "right+A+B", "A", "left")
GIF_LIMIT = 5_000_000


class HUD:
    def __init__(self, name, stage, q_values=False):
        self.name = name
        self.stage = stage
        self.q_values = q_values
        self.values = deque(maxlen=70)
        self.curiosity = deque(maxlen=70)

    def render(self, decision, rgb=None):
        frame = decision.frame if rgb is None else rgb
        panel = np.full((frame.shape[0], 240, 3), (19, 26, 37), np.uint8)

        def label(text, x, y, color=(225, 233, 239)):
            cv2.putText(
                panel,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                color,
                1,
                cv2.LINE_AA,
            )

        label(self.name, 8, 15)
        label(f"World {self.stage}   x {decision.x_pos}/{decision.stage_max_x}", 8, 33)
        progress = np.clip(decision.x_pos / max(1, decision.stage_max_x), 0, 1)
        cv2.rectangle(panel, (8, 38), (230, 43), (54, 62, 72), -1)
        cv2.rectangle(
            panel, (8, 38), (8 + int(222 * progress), 43), (104, 215, 188), -1
        )
        self.values.append(decision.value)
        label(f"{'max Q' if self.q_values else 'V(s)'} {decision.value:.3f}", 8, 60)
        self._trace(panel, self.values, 65, 24)
        for idx, (name, prob) in enumerate(zip(ACTIONS, decision.probabilities)):
            y = 106 + idx * 14
            color = (239, 188, 89) if idx == decision.action else (116, 168, 214)
            label(name, 8, y, color)
            cv2.rectangle(panel, (97, y - 7), (97 + int(prob * 119), y - 2), color, -1)
        if decision.intrinsic is not None:
            self.curiosity.append(decision.intrinsic)
            label(f"Curiosity {decision.intrinsic:.4f}", 8, 208)
            self._trace(panel, self.curiosity, 212, 20)
        if self.q_values:
            label("bars: softmax(Q)", 8, 230)
        return np.hstack([frame, panel])

    @staticmethod
    def _trace(panel, values, top, height):
        values = np.asarray(values)
        scaled = (values - values.min()) / max(float(np.ptp(values)), 1e-8)
        points = np.stack(
            [np.linspace(8, 229, len(values)), top + height * (1 - scaled)], 1
        )
        cv2.polylines(panel, [points.astype(np.int32)], False, (104, 215, 188), 1)


def compose_grid(clips):
    """Hold each shorter run's last frame until the longest run finishes."""
    if len(clips) != 4:
        raise ValueError("2x2 comparison requires four clips")
    previous = [None] * 4
    for frames in zip_longest(*clips):
        for index, frame in enumerate(frames):
            if frame is not None:
                previous[index] = frame
        if any(frame is None for frame in previous):
            raise ValueError("empty clip in comparison")
        yield np.vstack([np.hstack(previous[:2]), np.hstack(previous[2:])])


def mp4_writer(path, fps=20, height=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = ["-vf", f"scale=-2:{height}:flags=neighbor"] if height else []
    return imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        pixelformat="yuv420p",
        ffmpeg_params=scale + ["-threads", "2"],
    )


def encode(frames, mp4_path, gif_path=None, fps=20, height=None):
    """Stream the full MP4; select a bounded, evenly spaced GIF excerpt."""
    with mp4_writer(mp4_path, fps, height) as writer:
        count = 0
        for frame in frames:
            writer.append_data(frame)
            count += 1
    if not count:
        raise ValueError("No frames to encode")
    if gif_path is None:
        return
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    # Sample a continuous excerpt at source FPS so the animation preserves timing.
    start = max(0, (count - 100) // 2)
    pictures = []
    with imageio.get_reader(mp4_path, output_params=["-threads", "1"]) as reader:
        for idx in range(start, min(count, start + 100)):
            image = Image.fromarray(reader.get_data(idx))
            image.thumbnail((560, 360), Image.Resampling.LANCZOS)
            pictures.append(image)
    while pictures:
        pictures[0].save(
            gif_path,
            save_all=True,
            append_images=pictures[1:],
            duration=round(1000 / fps),
            loop=0,
            optimize=True,
        )
        if gif_path.stat().st_size < GIF_LIMIT:
            return
        pictures = pictures[: len(pictures) * 3 // 4]
    raise ValueError("Cannot fit GIF within byte budget")
