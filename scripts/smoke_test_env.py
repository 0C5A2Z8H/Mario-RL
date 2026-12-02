"""Phase 0. Verify the pinned emulator, objective coordinates, CUDA and 32 workers."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.envs.compat import ALL_STAGES, STAGE_MAX_X, GymCompatWrapper
from src.envs.factory import make_env, make_vec_env


def calibrate_endpoint(stage):
    """Instrument a separate ROM to reach the ORIGINAL goal tile in bounded time.

    Hold right+B, fix Mario's height and star timer, and remove non-goal collision
    tiles en route. In 1-2 leave the exit pipe/approach intact so the game itself
    switches areas. Never write the goal, player-float or world-complete flags.
    These diagnostic trajectories are excluded from all policy metrics.
    """
    adapter = GymCompatWrapper(stage)
    try:
        _, info = adapter.reset(seed=0)
        assert not info["flag_get"]
        ram = adapter.env.ram
        tiles = ram[0x500:0x6A0]
        areas = []
        for frame in range(1, 4501):
            x = int(info["x_pos"])
            area = int(ram[0x74E])  # ROM's AreaType, 2 underground, 3 castle
            if not areas or areas[-1] != area:
                areas.append(area)
            approach = stage == "1-2" and area == 2
            if not (approach and x > 2100):
                # Preserve the flagpole's shaft/top and Bowser's axe metatiles.
                tiles[(tiles != 0x24) & (tiles != 0x25) & (tiles != 0xC5)] = 0
            pipe = approach and x > 2450
            if not pipe:
                ram[0xCE], ram[0x9F] = 0x60, 0
            elif x < 2580:
                ram[0xCE] = 0x78
            ram[0xB5], ram[0x79F] = 1, 30
            _, _, term, _, info = adapter.step(0x82)
            if term:
                assert info["flag_get"], (stage, frame, info)
                assert int(info["x_pos"]) == STAGE_MAX_X[stage], (stage, info)
                if stage.endswith("-4"):
                    assert int(ram[0x770]) == 2, (
                        stage,
                        "missing end-of-world transition",
                    )
                if stage == "1-2":
                    assert areas == [2, 1], areas
                return {
                    "terminal_x": info["x_pos"],
                    "flag_get": True,
                    "terminated": True,
                    "game_mode": int(ram[0x770]),
                    "area_types": areas,
                    "frames": frame,
                }
        raise AssertionError(
            f"{stage} failed to reach the ROM goal within the calibration budget"
        )
    finally:
        adapter.close()


def verify_stages():
    calibrated = {}
    for stage in ALL_STAGES:
        env = make_env(stage, max_noop=0)
        try:
            obs, info = env.reset(seed=42)
            assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8
            obs, _, _, _, after = env.step(4)
            assert (
                after["stage_id"] == info["stage_id"] == stage
                and "raw_frame" not in after
            )
        finally:
            env.close()
        calibrated[stage] = calibrate_endpoint(stage)
    return calibrated


def verify_video():
    import imageio.v2 as imageio
    from PIL import Image

    env = make_env(record_rgb=True, max_noop=0)
    try:
        _, info = env.reset(seed=0)
        frames = [info["raw_frame"]]
        for _ in range(23):
            _, _, _, _, info = env.step(3)
            frames.append(info["raw_frame"])
        with TemporaryDirectory(prefix="mario-codec-") as tmp:
            mp4, gif = Path(tmp) / "probe.mp4", Path(tmp) / "probe.gif"
            imageio.mimsave(mp4, frames, fps=20, codec="libx264", macro_block_size=1)
            imageio.mimsave(gif, frames, duration=50, loop=0)
            with imageio.get_reader(mp4) as reader, Image.open(gif) as gif_reader:
                n_mp4 = reader.count_frames()
                assert n_mp4 == len(frames) and gif_reader.n_frames > 1
                assert reader.get_data(0).shape == (240, 256, 3)
                return {
                    "mp4_frames": n_mp4,
                    "gif_frames": gif_reader.n_frames,
                    "mp4_bytes": mp4.stat().st_size,
                    "gif_bytes": gif.stat().st_size,
                }
    finally:
        env.close()


def measure(steps, warmup):
    import torch

    from src.models.actor_critic import ActorCriticNet

    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    policy = ActorCriticNet().eval().cuda()
    with make_vec_env(32, ["1-1"], seed=42) as vec, torch.inference_mode():
        obs, _ = vec.reset()
        for t in range(warmup + steps):
            if t == warmup:
                torch.cuda.synchronize()
                start = perf_counter()
            # Include host-to-device transfer, CUDA policy sampling and observations over IPC.
            actions = policy.get_action_and_value(torch.from_numpy(obs).cuda())[0]
            obs, *_ = vec.step(actions.cpu().numpy())
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_reserved()
    assert peak < 4_000_000_000
    return {
        "num_envs": 32,
        "frame_skip": 4,
        "warmup_vector_steps": warmup,
        "measured_env_steps": steps * 32,
        "elapsed_seconds": elapsed,
        "env_steps_per_second": steps * 32 / elapsed,
        "method": "spawn NES + NatureCNN CUDA action sampling, no optimizer",
        "cuda_device": torch.cuda.get_device_name(),
        "capability": [12, 0],
        "torch_cuda": torch.version.cuda,
        "peak_reserved_bytes": peak,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/throughput_probe.json")
    )
    parser.add_argument("--steps", type=int, default=256, help="measured vector steps")
    parser.add_argument("--warmup", type=int, default=16, help="warmup vector steps")
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0:
        parser.error("invalid benchmark duration")
    versions = {
        pkg: version(pkg)
        for pkg in ["torch", "numpy", "gym", "nes-py", "gym-super-mario-bros"]
    }
    assert versions == {
        "torch": "2.10.0+cu130",
        "numpy": "1.26.4",
        "gym": "0.26.2",
        "nes-py": "8.2.1",
        "gym-super-mario-bros": "7.4.0",
    }
    result = {
        "versions": versions,
        "stage_endpoints": verify_stages(),
        "endpoint_protocol": "RAM-assisted traversal; original flagpole/axe collisions; "
        "excluded from policy metrics",
        "headless_video": verify_video(),
    }
    result.update(measure(args.steps, args.warmup))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
