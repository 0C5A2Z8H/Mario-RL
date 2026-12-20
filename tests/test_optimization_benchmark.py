from pathlib import Path

import pytest
import torch
from PIL import Image

from src.envs.factory import make_vec_env
from src.training.train_onpolicy import PolicyTrainer
from src.training.utils import load_config


def test_real_benchmark_iteration_includes_gradients_without_writes(
    tmp_path, monkeypatch
):
    from scripts.benchmark_optimizations import timed_iteration

    monkeypatch.chdir(tmp_path)
    cfg = load_config("ppo_1_1") | {
        "num_envs": 2,
        "rollout_steps": 3,
        "num_minibatches": 2,
        "num_epochs": 1,
    }
    trainer = PolicyTrainer(cfg, "cpu")
    before = trainer.model.actor.weight.detach().clone()
    with make_vec_env(2, backend="dummy") as vec:
        obs, _ = vec.reset()
        last, step, sample = timed_iteration(trainer, vec, obs, 0)
    assert step == sample["env_steps"] == 6
    assert last.shape == obs.shape
    assert 0 < sample["update_ms"] < 1000 * sample["elapsed_s"]
    assert not torch.equal(before, trainer.model.actor.weight)
    assert not list(Path.cwd().iterdir())


def test_aggregates_by_elapsed_time_and_same_encoder_baseline(tmp_path):
    from scripts.benchmark_optimizations import TIERS, aggregate, plot

    rows = []
    for backbone, multiplier in (("nature", 1), ("impala", 2)):
        for tier, level in enumerate(TIERS):
            for elapsed in (1.0, 3.0):
                rows.append(
                    {
                        "backbone": backbone,
                        "tier": level,
                        "repeat": 0,
                        "env_steps": 120,
                        "elapsed_s": elapsed * multiplier / (1 + tier),
                        "update_ms": 100 * elapsed,
                        "peak_allocated_mib": (100 - tier * 10) * elapsed,
                    }
                )
    summary = aggregate(rows)
    assert len(summary) == 8
    assert [s["env_steps_per_second"] for s in summary] == [
        60,
        120,
        180,
        240,
        30,
        60,
        90,
        120,
    ]
    assert summary[-1]["speedup"] == pytest.approx(4)
    assert summary[-1]["vram_reduction_pct"] == pytest.approx(30)
    assert summary[-1]["update_ms"] == 200
    assert summary[-1]["peak_allocated_mib"] == 210
    path = tmp_path / "fig.png"
    plot(
        {
            "summary": summary,
            "method": {
                "num_envs": 32,
                "device": "test",
                "compile_model": False,
                "rollout_steps": 128,
            },
        },
        path,
    )
    with Image.open(path) as im:
        assert im.info["dpi"][0] == pytest.approx(300, abs=0.1)
        assert im.convert("L").getextrema()[0] < 120


def test_progress_recovers_only_complete_compatible_blocks(tmp_path):
    from scripts.benchmark_optimizations import read_progress, save_progress

    path = tmp_path / "progress.json"
    settings = {"repeats": 2, "measured_rollouts_per_block": 2, "device": "test"}
    rows = [
        {"repeat": 0, "backbone": "nature", "tier": "baseline", "rollout": i}
        for i in range(2)
    ]
    assert read_progress(path, settings) == []
    save_progress(path, settings, rows)
    assert read_progress(path, settings | {"start_utc": "later"}) == rows
    with pytest.raises(ValueError, match="settings"):
        read_progress(path, settings | {"device": "mismatch"})
    save_progress(path, settings, rows[:1])
    with pytest.raises(ValueError, match="incomplete"):
        read_progress(path, settings)
