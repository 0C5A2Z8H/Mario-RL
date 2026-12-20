import random

import numpy as np
import pytest
import torch

from src.training.utils import capture_rng, load_config, restore_rng, train


def test_rng_resume():
    state = capture_rng()
    expected = (random.random(), np.random.rand(), torch.rand(2))
    restore_rng(state)
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    torch.testing.assert_close(torch.rand(2), expected[2], rtol=0, atol=0)


@pytest.mark.parametrize(
    "config_name", ["dqn_rainbow_lite", "ablation_icm_pure_curiosity"]
)
def test_split_training_matches_uninterrupted(tmp_path, config_name):
    config = load_config(config_name)
    config.update(
        total_steps=16,
        num_envs=1,
        rollout_steps=4,
        learning_starts=3,
        env_steps_per_update=2,
        batch_size=2,
        num_minibatches=2,
        num_epochs=1,
        buffer_size=32,
        target_update_freq=5,
        device="cpu",
        eval_interval=1000,
        checkpoint_interval=8,
        backend="dummy",
    )
    full = train(config, tmp_path / "full")
    train(config, tmp_path / "split", stop_at=8)
    split = train(config, tmp_path / "split", resume=True)
    for key in ["model", "target" if config["algo"] == "rainbow" else "icm"]:
        for name, tensor in full[key].items():
            torch.testing.assert_close(tensor, split[key][name], rtol=0, atol=0)
    assert full["global_step"] == split["global_step"] == 16


def test_batch_resume_starts_new_seed_and_preserves_unrecoverable_files(
    tmp_path, monkeypatch
):
    import sys

    from src.training import utils

    calls = []
    monkeypatch.setattr(utils, "train", lambda cfg, root, resume: calls.append(resume))
    monkeypatch.setattr(
        sys,
        "argv",
        ["trainer", "--config", "dqn_double", "--root", str(tmp_path), "--resume"],
    )
    utils.cli()
    assert calls == [False]
    folder = tmp_path / "checkpoints" / "main_ddqn_42"
    folder.mkdir(parents=True)
    (folder / "milestone_10pct.pt").touch()
    with pytest.raises(FileNotFoundError):
        utils.cli()
    (folder / "latest.pt").touch()
    utils.cli()
    assert calls[-1] is True


def test_pure_episode_logs_optimized_and_extrinsic_returns_across_resume():
    from src.training.train_onpolicy import PolicyTrainer

    config = load_config("ablation_icm_pure_curiosity") | {"num_envs": 1}
    torch.set_num_threads(1)
    obs = np.zeros((1, 4, 84, 84), np.uint8)
    rows = []

    class TwoSteps:
        count = 0

        def step(self, actions):
            self.count += 1
            end = self.count == 2
            infos = (
                [{"final_info": {"episode_metrics": {"shaped_return": 0.0}}}]
                if end
                else [{}]
            )
            return obs, np.array([0.0]), np.array([end]), np.array([False]), infos

    class Log:
        def write(self, step, kind, **fields):
            rows.append(fields["episode_metrics"])

    vec = TwoSteps()
    trainer = PolicyTrainer(config, "cpu")
    first, *_ = trainer.collect(vec, obs, 0, 1, Log())
    state = dict(
        trainer.state(), model=trainer.model.state_dict(), icm=trainer.icm.state_dict()
    )
    resumed = PolicyTrainer(config, "cpu")
    resumed.restore(state)
    second, *_ = resumed.collect(vec, obs, 1, 1, Log())
    total = sum(buf.steps[0]["rewards"].item() for buf in (first, second))
    assert total > 0
    assert rows[0]["shaped_return"] == pytest.approx(total)
    assert rows[0]["extrinsic_return"] == 0


def test_best_checkpoint_prefers_flags_then_progress(tmp_path, monkeypatch):
    from src.training import utils

    scores = iter([(0.0, 95.0), (0.5, 60.0), (0.5, 65.0), (0.0, 99.0)])
    monkeypatch.setattr(utils, "evaluate_score", lambda *args: next(scores))
    cfg = load_config("a2c_1_1") | {
        "num_envs": 1,
        "total_steps": 8,
        "rollout_steps": 2,
        "eval_interval": 2,
        "device": "cpu",
        "backend": "dummy",
    }
    train(cfg, tmp_path, stop_at=4)
    train(cfg, tmp_path, resume=True)
    path = tmp_path / "checkpoints" / "main_a2c_42"
    assert torch.load(path / "best_eval.pt", weights_only=False)["global_step"] == 6
    assert torch.load(path / "latest.pt", weights_only=False)["best"] == (0.5, 65.0)


def test_legacy_checkpoint_accepts_only_backward_compatible_defaults(tmp_path):
    cfg = load_config("ppo_1_1") | {
        "total_steps": 8,
        "num_envs": 1,
        "rollout_steps": 4,
        "num_epochs": 1,
        "num_minibatches": 1,
        "device": "cpu",
        "backend": "dummy",
    }
    defaults = {
        "action_conditioning": False,
        "amp_bf16": False,
        "compile_model": False,
        "random_shift_pad": 0,
    }
    old = {k: v for k, v in cfg.items() if k not in defaults}
    train(old, tmp_path, stop_at=4)
    with pytest.raises(ValueError, match="original"):
        train(cfg | defaults | {"action_conditioning": True}, tmp_path, resume=True)
    result = train(cfg | defaults, tmp_path, resume=True)
    assert result["global_step"] == 8
