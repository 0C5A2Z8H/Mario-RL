"""JSONL is the source for reports. TensorBoard mirrors scalar telemetry."""

import json
import os
import time
from pathlib import Path

import psutil
import torch
from torch.utils.tensorboard import SummaryWriter


class Logger:
    def __init__(self, root, config, step=0, wall_seconds=0):
        run = f"{config['run_id']}_{config['seed']}"
        path = Path(root) / "outputs" / "runs" / run / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and step:
            # Drop any tail logged after the last durable checkpoint.
            tmp = path.with_suffix(".recover")
            with path.open() as src, tmp.open("w") as dst:
                for line in src:
                    try:
                        if json.loads(line)["step"] <= step:
                            dst.write(line)
                    except json.JSONDecodeError:
                        break
            os.replace(tmp, path)
        self.file = path.open("a" if step else "w", buffering=1)
        self.writer = SummaryWriter(
            str(Path(root) / "outputs" / "tb" / run),
            purge_step=step + 1 if step else None,
        )
        self.identity = {
            k: config[k] for k in ("run_id", "seed", "algo", "backbone", "reward_mode")
        }
        self.started = time.monotonic() - wall_seconds
        self.last_log = time.monotonic()
        self.last_step = step

    @property
    def elapsed(self):
        return time.monotonic() - self.started

    def write(self, step, kind, **fields):
        row = dict(
            self.identity, step=step, wall_seconds=self.elapsed, kind=kind, **fields
        )
        self.file.write(json.dumps(row, allow_nan=False) + "\n")
        for key, value in fields.items():
            if isinstance(value, (float, int)):
                self.writer.add_scalar(f"{kind}/{key}", value, step)

    def training(self, step, **metrics):
        now = time.monotonic()
        self.write(
            step,
            "train",
            env_steps_per_second=(step - self.last_step)
            / max(now - self.last_log, 1e-9),
            rss_bytes=psutil.Process().memory_info().rss,
            cuda_peak_bytes=torch.cuda.max_memory_allocated()
            if torch.cuda.is_initialized()
            else 0,
            **metrics,
        )
        self.last_log, self.last_step = now, step

    def close(self):
        self.file.close()
        self.writer.close()
