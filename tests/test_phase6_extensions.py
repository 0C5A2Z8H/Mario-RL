"""Phase 6 hypotheses are tested with bounded updates and independent artifacts."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from src.envs.factory import TRAIN_STAGES, make_env, make_vec_env
from src.eval.evaluate import load_policy
from src.training.train_onpolicy import PolicyTrainer
from src.training.utils import PROJECT, load_config, train

EXTENSIONS = (
    "ext_ppo_prev_action",
    "ext_multistage_impala_rad_plr",
    "ext_rnd_pure_curiosity",
    "ablation_rainbow_no_nstep",
    "ablation_rainbow_no_per",
    "ablation_rainbow_no_dueling",
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_random_shift_uses_one_integer_crop_per_stack(device):
    from src.models.augmentation import RandomShiftAug

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(29)
    # Channel differences must survive a crop, including replicated boundaries.
    base = torch.arange(25, device=device, dtype=torch.uint8).reshape(1, 1, 5, 5)
    x = torch.cat([base + c * 30 for c in range(4)], dim=1).repeat(32, 1, 1, 1)
    assert RandomShiftAug(0)(x) is x
    with pytest.raises(ValueError):
        RandomShiftAug(-1)
    out = RandomShiftAug(2)(x)
    assert out.dtype == x.dtype and out.device == x.device and out.shape == x.shape
    padded = np.pad(x[0].cpu().numpy(), ((0, 0), (2, 2), (2, 2)), mode="edge")
    crops = {
        padded[:, i : i + 5, j : j + 5].tobytes() for i in range(5) for j in range(5)
    }
    observed = {item.tobytes() for item in out.cpu().numpy()}
    assert len(observed) > 1 and observed <= crops


def test_ppo_augmented_behavior_is_reused_for_log_ratios():
    from src.agents.ppo import ppo_objective

    cfg = load_config("ppo_1_1") | {"random_shift_pad": 4, "num_envs": 4}
    trainer = PolicyTrainer(cfg, "cpu")
    with make_vec_env(4, backend="dummy", max_noop=0) as vec:
        original, _ = vec.reset(seed=24)
        result, *_ = trainer.collect(vec, original, 0, 3, None)
    batch = result.finish()
    assert not np.array_equal(original, batch["obs"][:4].numpy())
    with torch.no_grad():
        metrics = ppo_objective(trainer.model, batch, 0.15, True, True)
    assert metrics["approx_kl"].abs().item() < 1.0e-7


def test_adaptive_plr_is_seeded_favors_unfinished_stages_and_resumes():
    from src.envs.compat import MultiStageMarioEnv

    class Level:
        def __init__(self, stage):
            self.stage = stage

        def reset(self, **kwargs):
            return np.zeros(1, np.uint8), {"stage_id": self.stage}

        def step(self, action):
            cleared = self.stage == "1-1"
            metrics = {
                "flag_get": int(cleared),
                "stage_progress_pct": 100 if cleared else 10,
            }
            return np.zeros(1, np.uint8), 0.0, True, False, {"episode_metrics": metrics}

        def close(self):
            pass

    def simulate(env, length):
        visited = []
        for _ in range(length):
            _, info = env.reset()
            visited.append(info["stage_id"])
            env.step(0)
        return visited

    env = MultiStageMarioEnv(["1-1", "1-3"], Level, "adaptive_plr")
    assert env.reset(seed=11)[1]["stage_id"] == "1-1"
    env.step(0)
    assert simulate(env, 1) == ["1-3"]
    simulate(env, 200)
    state = env.state_dict()
    choices = simulate(env, 200)
    assert 120 < choices.count("1-3") < 200
    assert min(env.stage_probabilities) >= 0.05
    restored = MultiStageMarioEnv(["1-1", "1-3"], Level, "adaptive_plr")
    restored.load_state_dict(state)
    assert simulate(restored, 200) == choices
    assert restored.state_dict() == env.state_dict()


def test_rnd_observation_moments_and_target_are_frozen_between_collections():
    from src.models.rnd import RNDModule

    module = RNDModule()
    obs = torch.zeros(2, 4, 84, 84, dtype=torch.uint8)
    obs[1, -1].fill_(255)
    module.update_observation_stats(obs)
    assert module.obs_mean.mean().item() == pytest.approx(0.5, abs=1.0e-4)
    assert module.obs_var.mean().item() == pytest.approx(0.25, abs=1.0e-4)
    before = {k: t.clone() for k, t in module.state_dict().items()}
    optimizer = torch.optim.Adam(module.predictor.parameters(), lr=1.0e-4)
    reward = module.intrinsic_reward(obs, obs, torch.tensor([0, 1]))
    assert reward.shape == (2,) and (reward > 0).all() and not reward.requires_grad
    loss, _ = module.loss(obs, obs, torch.tensor([6, 2]))
    torch.testing.assert_close(loss, reward.mean())
    loss.backward()
    optimizer.step()
    assert all(
        not p.requires_grad and p.grad is None for p in module.target.parameters()
    )
    assert any(
        not torch.equal(before[k], t)
        for k, t in module.state_dict().items()
        if k.startswith("predictor.")
    )
    for key, t in module.state_dict().items():
        if not key.startswith("predictor."):
            torch.testing.assert_close(before[key], t, rtol=0, atol=0)


def test_rnd_moments_merge_uneven_batches_per_pixel():
    from src.models.rnd import RNDModule

    module = RNDModule()
    torch.manual_seed(42)
    obs = torch.randint(256, (7, 4, 84, 84), dtype=torch.uint8)
    for batch in obs.split([1, 4, 2]):
        module.update_observation_stats(batch)
    frames = obs[:, -1:].double() / 255
    # The initial 1e-4 pseudo-count has zero mean and unit variance.
    count = 7.0001
    mean = frames.sum(0, keepdim=True) / count
    var = (frames.square().sum(0, keepdim=True) + 1e-4) / count - mean.square()
    assert module.obs_count.item() == pytest.approx(count)
    torch.testing.assert_close(module.obs_mean, mean.float(), rtol=0, atol=1e-6)
    torch.testing.assert_close(module.obs_var, var.float(), rtol=0, atol=1e-6)


def test_explicit_icm_accepts_legacy_auxiliary_state():
    cfg = load_config("ablation_icm_pure_curiosity") | {"num_envs": 2}
    legacy = PolicyTrainer(cfg, "cpu")
    legacy.normalizer.update(np.array([1.0, 2.0]), np.array([False, True]))
    state = dict(
        legacy.state(), model=legacy.model.state_dict(), icm=legacy.icm.state_dict()
    )
    cfg.pop("icm")
    restored = PolicyTrainer(cfg | {"curiosity_type": "icm"}, "cpu")
    restored.restore(state)
    assert restored.curiosity is restored.icm and restored.rnd is None
    np.testing.assert_array_equal(restored.normalizer.returns, [1.0, 0.0])
    for key, tensor in legacy.icm.state_dict().items():
        torch.testing.assert_close(
            restored.icm.state_dict()[key], tensor, atol=0, rtol=0
        )


def test_rnd_uses_true_final_frame_and_zero_external_signal():
    c = load_config("ext_rnd_pure_curiosity") | {"num_envs": 1}
    env = make_env(reward_mode=c["reward_mode"], max_noop=0, max_stuck_steps=1)
    try:
        env.reset(seed=1)
        _, reward, _, truncated, _ = env.step(0)
        assert reward == 0.0 and truncated
    finally:
        env.close()
    obs = np.zeros((1, 4, 84, 84), np.uint8)
    terminal = np.full_like(obs[0], 255)
    logged = []

    class Truncated:
        def step(self, actions):
            info = {
                "terminal_observation": terminal,
                "final_info": {"episode_metrics": {"shaped_return": 0.0}},
            }
            return (
                obs,
                np.zeros(1, np.float32),
                np.array([False]),
                np.array([True]),
                [info],
            )

    class Logger:
        def write(self, step, kind, **fields):
            logged.append(fields["episode_metrics"])

    trainer = PolicyTrainer(c, "cpu")
    buf, *_ = trainer.collect(Truncated(), obs, 0, 1, Logger())
    batch = buf.finish()
    assert batch["next_obs"].min().item() == 255
    assert trainer.rnd.obs_mean.mean().item() > 0.99
    assert logged[0]["extrinsic_return"] == 0.0
    assert logged[0]["shaped_return"] == batch["rewards"].item() > 0


@pytest.mark.parametrize("name", EXTENSIONS)
def test_extension_split_resume_and_inference(tmp_path, name):
    cfg = load_config(name)
    cfg.update(
        total_steps=16,
        num_envs=2,
        rollout_steps=4,
        num_epochs=1,
        num_minibatches=2,
        buffer_size=32,
        batch_size=4,
        learning_starts=6,
        env_steps_per_update=4,
        target_update_freq=8,
        max_stuck_steps=3,
        device="cpu",
        backend="dummy",
        eval_interval=1000,
        log_interval=8,
    )
    full = train(cfg, tmp_path / "full")
    train(cfg, tmp_path / "split", stop_at=8)
    resumed = train(cfg, tmp_path / "split", resume=True)
    for key in ("model", "rnd", "target"):
        if key in full:
            for field, tensor in full[key].items():
                torch.testing.assert_close(tensor, resumed[key][field], rtol=0, atol=0)
    directory = f"{cfg['run_id']}_{cfg['seed']}"
    path = tmp_path / "split/checkpoints" / directory
    model, _, auxiliary = load_policy(path / "final.pt")
    output = model(torch.zeros((1, 4, 84, 84), dtype=torch.uint8))
    logits = output[0] if cfg["algo"] == "ppo" else output
    assert logits.shape == (1, 7)
    if name == "ext_rnd_pure_curiosity":
        assert auxiliary is not None
        latest = torch.load(path / "latest.pt", weights_only=False)
        assert "rnd_optimizer" in latest and "normalizer" in latest
        rows = [
            json.loads(line)
            for line in (tmp_path / "split/outputs/runs" / directory / "events.jsonl")
            .read_text()
            .splitlines()
        ]
        assert any(
            "rnd/predictor_loss" in r and r["rnd/intrinsic_reward_mean"] > 0
            for r in rows
        )
    if name == "ext_multistage_impala_rad_plr":
        assert tuple(cfg["stages"]) == TRAIN_STAGES
        assert cfg["stage_strategy"] == "adaptive_plr"


def test_rainbow_configs_remove_exactly_one_component():
    base = load_config("dqn_rainbow_lite")
    for name, key, value in zip(
        EXTENSIONS[3:],
        ("n_step", "prioritized", "dueling"),
        (1, False, False),
        strict=True,
    ):
        cfg = load_config(name)
        assert cfg[key] == value
        assert {k for k in base if base[k] != cfg[k]} == {"run_id", key}


def test_launcher_dry_run_selects_six_unique_runs_and_never_writes(tmp_path):
    args = [
        "bash",
        str(PROJECT / "scripts/run_phase6_extensions.sh"),
        "--root",
        str(tmp_path),
        "--dry-run",
    ]
    out = subprocess.run(
        args, check=True, text=True, capture_output=True
    ).stdout.splitlines()
    assert len(out) == 6
    assert all("--resume" in line for line in out)
    assert all(any(f"--config {name} " in line for line in out) for name in EXTENSIONS)
    assert len({load_config(name)["run_id"] for name in EXTENSIONS}) == 6
    assert not list(Path(tmp_path).iterdir())


def test_formula_map_resolves_phase6_symbols_without_rewriting_metrics(tmp_path):
    import ast
    import re

    from scripts.generate_report_assets import formula_map

    metrics = tmp_path / "outputs/FINAL_METRICS_REPORT.md"
    metrics.parent.mkdir()
    metrics.write_text("frozen")
    path = formula_map(tmp_path)
    assert metrics.read_text() == "frozen"
    expected = {
        "ActorCriticNet.features",
        "ActorCriticNet.get_value",
        "VisualEncoder._timeout_features",
        "PolicyTrainer.collect",
        "RolloutBuffer.finish",
        "SharedMemoryVecEnv._receive",
        "RandomShiftAug.forward",
        "MultiStageMarioEnv._update_difficulty",
        "RNDModule.forward",
        "DecisionTail.summary",
        "paired_replay",
        "gradient_probe",
        "timed_iteration",
        "aggregate",
    }
    actual = set()
    for symbol, rel, start, end in re.findall(
        r"`([^`]+)` \| \[[^\]]+\]\(\.\./((?:src|scripts)/[^#]+)#L(\d+)-L(\d+)\)",
        path.read_text(),
    ):
        tree = ast.parse((PROJECT / rel).read_text())
        for part in symbol.split("."):
            tree = next(n for n in tree.body if getattr(n, "name", None) == part)
        assert (int(start), int(end)) == (tree.lineno, tree.end_lineno)
        actual.add(symbol)
    assert expected <= actual


def test_smoke_preserves_shm_extensions_and_bounds_each_config():
    from scripts.run_smoke_pipeline import smoke_config

    for name in EXTENSIONS:
        cfg = load_config(name)
        smoke = smoke_config(cfg, 128, "cpu")
        if cfg["backend"] == "shm":
            assert smoke["backend"] == "shm"
        assert smoke["total_steps"] == 128
        assert cfg["total_steps"] > 128
        assert smoke["num_envs"] * smoke["rollout_steps"] == 64
