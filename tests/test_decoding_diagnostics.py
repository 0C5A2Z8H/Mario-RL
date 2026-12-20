"""The diagnostic must use executed buttons, only the tail, and paired seeds."""

import numpy as np
import pytest
import torch

from src.envs.factory import make_env
from src.eval.evaluate import evaluate
from src.models.actor_critic import ActorCriticNet


def test_sticky_reports_executed_button():
    env = make_env(sticky_prob=1, max_noop=0)
    try:
        env.reset(seed=5)
        assert env.step(4)[-1]["executed_action"] == 0
    finally:
        env.close()


def test_observer_matches_trials_without_changing_seeded_rollout():
    cfg = {"algo": "ppo", "reward_mode": "shaped"}
    kwargs = {
        "episodes": 3,
        "seed": 77,
        "num_envs": 1,
        "max_steps": 5,
        "protocol": "sticky",
    }
    model = ActorCriticNet()
    reference = evaluate(model, cfg, **kwargs)
    decisions = []

    def record(trial, obs, action, probabilities, info):
        assert probabilities.sum() == pytest.approx(1)
        assert obs.shape == (4, 84, 84)
        decisions.append((trial, action, info["executed_action"]))

    assert evaluate(model, cfg, on_step=record, **kwargs) == reference
    assert [t for t, _, _ in decisions] == [0] * 5 + [1] * 5 + [2] * 5


def test_stuck_profile_counts_executed_a_not_just_argmax():
    from scripts.diagnose_decoding_deadlock import DecisionTail, summarize

    tail = DecisionTail(window=2)
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    p = np.array([0, 0.2, 0.1, 0.1, 0.5, 0.1, 0])
    tail.add(obs, 1, p, {"executed_action": 0})
    tail.add(obs, 4, p, {"executed_action": 1})
    obs[0, 40, 40] = 1
    tail.add(obs, 4, p, {"executed_action": 4})
    profile = tail.summary()
    assert profile["held_a_pct"] == 50
    assert profile["static_stack_pct"] == 50
    assert profile["mean_probabilities"] == pytest.approx(p)
    assert profile["requested_counts"] == [0, 0, 0, 0, 2, 0, 0]
    records = [
        {
            "death_cause": "stuck",
            "terminal_x_pos": 12,
            "flag_get": 0,
            "max_x_pos": 23,
            "stage_progress_pct": 10,
            "tail": profile,
        },
        {
            "death_cause": "flag",
            "terminal_x_pos": 3161,
            "flag_get": 1,
            "max_x_pos": 3161,
            "stage_progress_pct": 100,
        },
    ]
    stats = summarize(records)
    assert stats["stuck_x_counts"] == {"12": 1}
    assert stats["stuck_pct"] == stats["flag_pct"] == 50
    assert stats["stage_progress_pct"] == 55


def test_diagnostic_uses_independent_outputs_and_full_grid(tmp_path):
    from PIL import Image

    from scripts.diagnose_decoding_deadlock import run

    model = ActorCriticNet()
    directory = tmp_path / "checkpoints" / "main_ppo_42"
    directory.mkdir(parents=True)
    torch.save(
        {
            "config": {
                "algo": "ppo",
                "run_id": "main_ppo",
                "seed": 42,
                "backbone": "nature",
                "reward_mode": "shaped",
            },
            "model": model.state_dict(),
        },
        directory / "final.pt",
    )
    data = run(
        tmp_path,
        device="cpu",
        runs={"main_ppo": (42,)},
        episodes=1,
        num_envs=1,
        max_steps=3,
    )
    assert len(data["summary"]) == 6
    assert {row["episodes"][0]["trial_seed"] for row in data["runs"]} == {10042}
    assert not (tmp_path / "outputs/runs").exists()
    assert (tmp_path / "outputs/decoding_diagnostics.json").is_file()
    with Image.open(
        tmp_path / "report/figures/10_diag_greedy_vs_stochastic_deadlock.png"
    ) as im:
        assert im.info["dpi"][0] == pytest.approx(300, abs=0.1)
        assert np.asarray(im).std() > 5


def test_release_changes_jump_with_same_observation_but_keeps_other_buttons():
    from scripts.decoding_probes import ButtonTrace, paired_replay
    from src.eval.evaluate import evaluation_pool

    options = {
        "stage": "1-1",
        "max_noop": 0,
        "sticky_prob": 0.0,
        "max_stuck_steps": 500,
        "reward_mode": "shaped",
    }
    with evaluation_pool(1) as pool:
        trace = ButtonTrace(window=16)
        obs, _ = pool.reset_selected({0: 111}, options)[0]
        # Jump in place, land, keep A held. A single release enables a new jump.
        for _ in range(48):
            new, _, term, trunc, info = pool.step_selected({0: 5})[0]
            assert not (term or trunc)
            trace.add(obs, 5, info)
            obs = new
        row = {"trial_seed": 111, "death_cause": "stuck"}
        paired_replay(pool, options, [row], [trace])
    result = row["button_probe"]
    assert result["original"] == 5
    assert result["replacement"] == 0
    assert result["same_stack_after_flip"]
    assert result["next_y_delta"] > 0
    assert result["max_x_delta"] == 0


def test_frozen_gradient_probe_does_not_optimize():
    from scripts.decoding_probes import gradient_probe
    from src.envs.factory import make_vec_env
    from src.training.utils import load_config

    cfg = load_config("a2c_1_1")
    model = ActorCriticNet()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with make_vec_env(2, backend="dummy") as vec:
        result = gradient_probe(model, cfg, vec, length=4)
    assert result["samples"] == 8
    assert result["actor_norm"] > 0 and result["critic_norm"] > 0
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())
