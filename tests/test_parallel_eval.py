import numpy as np
import pytest
import torch
from torch import nn

from src.eval.evaluate import (
    PROTOCOLS,
    episode,
    evaluate,
    evaluate_checkpoint,
    load_policy,
)
from src.models.q_network import DuelingQNetwork, QNetwork


class RightPolicy(nn.Module):
    """Greedy right with an observation-dependent Q to detect trajectory mix-ups."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([0, 2, 0, 0, 0, 0, 0.0]))
        self.batches = []

    def forward(self, observations):
        self.batches.append(len(observations))
        return self.bias + observations.float().mean(dim=(1, 2, 3))[:, None] / 255


@pytest.mark.parametrize("algo,dueling", [("ddqn", True), ("rainbow", False)])
def test_checkpoint_uses_configured_dueling(tmp_path, algo, dueling):
    cls = DuelingQNetwork if dueling else QNetwork
    original = cls(num_actions=5)
    path = tmp_path / "final.pt"
    torch.save(
        {
            "model": original.state_dict(),
            "config": {
                "algo": algo,
                "dueling": dueling,
                "backbone": "nature",
                "num_actions": 5,
            },
        },
        path,
    )
    loaded, _, _ = load_policy(path)
    assert isinstance(loaded, cls)
    assert loaded(torch.zeros(1, 4, 84, 84)).shape[-1] == 5


def test_parallel_evaluation_matches_seeded_scalar_trajectories():
    model = RightPolicy()
    cfg = {"algo": "ddqn", "reward_mode": "shaped", "gamma": 0.98}
    kwargs = {"stage": "1-1", "protocol": "sticky", "episodes": 3, "seed": 42}
    result = evaluate(model, cfg, **kwargs, num_envs=2)
    assert model.training and max(model.batches) == 2
    noop, sticky = PROTOCOLS["sticky"]
    reference = [
        episode(model, cfg, "1-1", seed=42 + i, max_noop=noop, sticky_prob=sticky)
        for i in range(3)
    ]
    assert [
        dict(m, trial_seed=42 + i) for i, (m, _, _) in enumerate(reference)
    ] == result["episodes"]
    assert result["predicted_mean_q"] == pytest.approx(
        np.concatenate([v for _, v, _ in reference]).mean()
    )
    assert result["empirical_mc_return"] == pytest.approx(
        np.concatenate([r for _, _, r in reference]).mean()
    )


class StochasticACPolicy(nn.Module):
    """Non-degenerate actor-critic logits to verify seeded stochastic parity."""

    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([0.1, 0.9, 0.8, 0.6, 0.7, 0.2, -0.3]))

    def forward(self, observations):
        scale = observations.float().mean(dim=(1, 2, 3)) / 255
        logits = self.logits.unsqueeze(0) + scale[:, None] * 0.2
        return logits, scale


def test_parallel_stochastic_policy_matches_seeded_scalar_trajectories():
    model = StochasticACPolicy()
    cfg = {"algo": "ppo", "reward_mode": "shaped", "gamma": 0.99}
    result = evaluate(
        model, cfg, stage="1-1", protocol="noop", episodes=3, seed=55, max_steps=16, num_envs=2
    )
    assert result["decoding"] == "stochastic"
    noop, sticky = PROTOCOLS["noop"]
    reference = [
        episode(
            model,
            cfg,
            "1-1",
            seed=55 + i,
            max_noop=noop,
            sticky_prob=sticky,
            max_steps=16,
        )
        for i in range(3)
    ]
    assert [
        dict(m, trial_seed=55 + i) for i, (m, _, _) in enumerate(reference)
    ] == result["episodes"]
    greedy = evaluate(
        model,
        cfg,
        stage="1-1",
        protocol="noop",
        episodes=1,
        seed=55,
        max_steps=8,
        num_envs=1,
        greedy=True,
    )
    assert greedy["decoding"] == "greedy"


def test_checkpoint_evaluation_bounded_and_has_identity(tmp_path):
    cfg = {
        "algo": "ddqn",
        "dueling": False,
        "reward_mode": "shaped",
        "backbone": "nature",
        "num_actions": 7,
        "seed": 73,
        "run_id": "test",
        "stages": ["1-1"],
    }
    path = tmp_path / "best_eval.pt"
    torch.save(
        {"config": cfg, "global_step": 8, "model": QNetwork().state_dict()}, path
    )
    rows = list(
        evaluate_checkpoint(path, episodes=1, max_steps=2, num_envs=1, device="cpu")
    )
    assert [row["protocol"] for row in rows] == list(PROTOCOLS)
    for row in rows:
        assert row["checkpoint_name"] == path.name
        (metrics,) = row["episodes"]
        assert metrics["trial_seed"] == cfg["seed"] + 10000
        assert metrics["episode_steps"] == 2 and metrics["death_cause"] == "step_limit"
        assert 0 <= metrics["stage_progress_pct"] <= 100


@pytest.mark.parametrize("limits", [True, False])
@pytest.mark.parametrize("position, expected", [(110, 100), (-5, 0)])
def test_episode_progress_is_clamped_without_changing_distance(
    position, expected, limits
):
    from src.eval.evaluate import EpisodeTrace

    info = {
        "stage_id": "1-1",
        "stage_max_x": 100,
        "x_pos": position,
        "flag_get": False,
        "score": 0,
        "raw_reward": 0.0,
        "episode_metrics": {
            "stage_progress_pct": float(position),
            "max_x_pos": position,
        },
    }
    trace = EpisodeTrace(position)
    metrics = trace.record(
        0.0, 0.0, not limits, False, info, max_steps=1 if limits else None
    )
    assert metrics["max_x_pos"] == position
    assert metrics["stage_progress_pct"] == expected
