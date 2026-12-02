#!/usr/bin/env python
"""Measure parameter counts and median forward latency (warm model, synchronized CUDA)."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.actor_critic import ActorCriticNet
from src.models.icm import ICMModule
from src.models.q_network import DuelingQNetwork, QNetwork


@torch.inference_mode()
def measure_models(device, batch_size=32, repeats=30):
    device = torch.device(device)
    obs = torch.randint(256, (batch_size, 4, 84, 84), device=device, dtype=torch.uint8)
    actions = torch.randint(7, (batch_size,), device=device)
    rows = []
    for name, model in [
        ("NatureCNN-DQN", QNetwork()),
        ("NatureCNN-Dueling", DuelingQNetwork()),
        ("NatureCNN-AC", ActorCriticNet()),
        ("IMPALA-AC", ActorCriticNet("impala")),
        ("ICMModule", ICMModule()),
    ]:
        model.to(device).eval()
        args = (obs, obs, actions) if isinstance(model, ICMModule) else (obs,)
        parts = {
            label: sum(p.numel() for p in module.parameters())
            for label, module in model.named_children()
        }
        total = sum(parts.values())
        durations = []
        for i in range(repeats + 5):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            model(*args)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if i >= 5:
                durations.append((time.perf_counter() - started) * 1000)
        rows.append(
            {
                "model": name,
                "parameters": total,
                "forward_ms": statistics.median(durations),
                "modules": {
                    k: {"parameters": v, "percent": 100 * v / total}
                    for k, v in parts.items()
                },
            }
        )
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "batch_size": batch_size,
        "repeats": repeats,
        "models": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    stats = measure_models(args.device, args.batch_size, args.repeats)
    print(
        f"{stats['device_name']} | batch={args.batch_size} | median of {args.repeats} forward passes"
    )
    print("model               parameters   forward (ms)  module counts (share)")
    for row in stats["models"]:
        parts = ", ".join(
            f"{k} {v['parameters']:,} ({v['percent']:.2f}%)"
            for k, v in row["modules"].items()
        )
        print(
            f"{row['model']:18} {row['parameters']:11,}   {row['forward_ms']:10.3f}  {parts}"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
