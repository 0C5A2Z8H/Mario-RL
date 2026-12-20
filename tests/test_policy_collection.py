"""End-to-end value reuse, terminal state handling and policy history."""

import numpy as np
import pytest
import torch

from src.buffers.rollout_buffer import compute_gae
from src.training.train_onpolicy import PolicyTrainer
from src.training.utils import load_config


def frames(values):
    return np.broadcast_to(
        np.array(values, np.uint8)[:, None, None, None], (len(values), 4, 84, 84)
    ).copy()


class MixedBoundaries:
    starts = (1, 2, 3)
    # (observations after auto-reset, real next observations, term, trunc)
    steps = (
        ([4, 5, 6], [4, 25, 6], [0, 1, 0], [0, 0, 0]),
        ([7, 8, 9], [27, 8, 29], [0, 0, 1], [1, 0, 1]),
        ([10, 11, 12], [10, 11, 12], [0, 0, 0], [0, 0, 0]),
        ([13, 14, 15], [13, 34, 35], [0, 0, 1], [0, 1, 0]),
    )

    def __init__(self):
        self.index = 0

    def step(self, actions):
        new, successor, term, trunc = self.steps[self.index]
        self.index += 1
        infos = [{"executed_action": (self.index + i) % 7} for i in range(3)]
        for i in range(3):
            if term[i] or trunc[i]:
                infos[i]["terminal_observation"] = frames([successor[i]])[0]
        return (
            frames(new),
            np.array([0.5, 1.0, -1.0], np.float32),
            np.array(term, bool),
            np.array(trunc, bool),
            infos,
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("conditioned", [False, True])
@pytest.mark.parametrize("backbone", ["nature", "impala"])
def test_single_pass_gae_matches_double_forward_on_mixed_boundaries(
    backbone, conditioned, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(123)
    config = load_config("ppo_1_1") | {
        "num_envs": 3,
        "backbone": backbone,
        "action_conditioning": conditioned,
    }
    trainer = PolicyTrainer(config, device)
    start = frames(MixedBoundaries.starts)
    with torch.no_grad():
        explicit = torch.stack(
            [
                trainer.model.get_value(
                    torch.as_tensor(frames(successor), device=device),
                    [(t + 1 + i) % 7 for i in range(3)] if conditioned else None,
                ).cpu()
                for t, (_, successor, _, _) in enumerate(MixedBoundaries.steps)
            ]
        )
    calls = []
    hook = trainer.model.encoder.register_forward_pre_hook(
        lambda _, inputs: calls.append(len(inputs[0]))
    )
    rollout, obs, step, _ = trainer.collect(MixedBoundaries(), start, 0, 4, None)
    hook.remove()
    batch = rollout.finish()
    assert step == 12
    np.testing.assert_array_equal(obs, frames([13, 14, 15]))
    terms = torch.tensor([r[2] for r in MixedBoundaries.steps], dtype=torch.bool)
    truncs = torch.tensor([r[3] for r in MixedBoundaries.steps], dtype=torch.bool)
    expected = compute_gae(
        batch["rewards"].reshape(4, 3),
        batch["values"].reshape(4, 3),
        explicit,
        terms,
        truncs,
    )
    for key, values in zip(("advantages", "returns"), expected, strict=True):
        torch.testing.assert_close(batch[key], values.flatten(), atol=1e-6, rtol=0)
    # Four action batches, one intermediate truncation only, one final bootstrap.
    assert calls == [3, 3, 1, 3, 3, 3]
    trainer.c["single_pass_gae"] = False
    if conditioned:
        trainer.prev_actions.fill(-1)
    old, *_ = trainer.collect(MixedBoundaries(), start, 0, 4, None)
    reference = old.finish()
    for key in ("advantages", "returns"):
        torch.testing.assert_close(batch[key], reference[key], atol=1e-6, rtol=0)


@pytest.mark.parametrize("backbone", ["nature", "impala"])
def test_cuda_sparse_bootstrap_matches_32_slots_at_large_value_scale(backbone):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(123)
    config = load_config("ppo_1_1") | {
        "backbone": backbone,
        "action_conditioning": True,
    }
    trainer = PolicyTrainer(config, "cuda")
    rng = np.random.default_rng(26)
    frames = rng.integers(0, 256, (32, 4, 84, 84), dtype=np.uint8)
    executed = np.arange(32) % 7
    infos = [{"terminal_observation": frame} for frame in frames]
    with torch.no_grad():
        # Large learned values make precision changes easier to detect.
        trainer.model.critic.weight.mul_(128)
        full = trainer.model.get_value(torch.as_tensor(frames, device="cuda"), executed)
        for size in (1, 2, 5, 16, 25, 31):
            slots = rng.choice(32, size, replace=False)
            truncated = np.zeros(32, dtype=bool)
            truncated[slots] = True
            actual = trainer._bootstrap(
                None, executed, np.zeros(32, dtype=bool), truncated, infos
            )
            torch.testing.assert_close(
                actual[slots], full.cpu()[slots], rtol=0, atol=1e-6
            )
            assert not actual[~truncated].count_nonzero()


def test_conditioned_rollout_uses_executed_actions_resets_and_restores():
    config = load_config("ppo_1_1") | {"num_envs": 3, "action_conditioning": True}
    trainer = PolicyTrainer(config, "cpu")
    vec = MixedBoundaries()
    rollout, obs, step, _ = trainer.collect(vec, frames(vec.starts), 0, 2, None)
    batch = rollout.finish()
    assert batch["prev_actions"].tolist() == [-1, -1, -1, 1, -1, 3]
    saved = dict(trainer.state(), model=trainer.model.state_dict())
    resumed = PolicyTrainer(config, "cpu")
    resumed.restore(saved)
    more, *_ = resumed.collect(vec, obs, step, 2, None)
    next_batch = more.finish()
    assert next_batch["prev_actions"].tolist() == [-1, 3, -1, 3, 4, 5]
    # A truncated transition uses its executed action at the real terminal frame.
    with torch.no_grad():
        v = resumed.model.get_value(torch.from_numpy(frames([27])), torch.tensor([2]))
    torch.testing.assert_close(
        batch["returns"][3], 0.5 + 0.99 * v[0], atol=1e-6, rtol=0
    )
    assert resumed.prev_actions.tolist() == [4, -1, -1]


def test_conditioning_zero_sentinel_and_both_heads():
    from src.models.actor_critic import ActorCriticNet

    model = ActorCriticNet(action_conditioning=True)
    obs = torch.zeros((3, 4, 84, 84), dtype=torch.uint8)
    with torch.no_grad():
        model.actor.weight[:, -7:] = torch.eye(7)
        model.critic.weight[:, -7:] = torch.arange(1.0, 8.0)
    logits, values = model(obs, torch.tensor([-1, 0, 6]))
    assert values.tolist() == [0.0, 1.0, 7.0]
    assert logits[0].count_nonzero() == 0
    assert logits[1:].argmax(-1).tolist() == [0, 6]
    assert model(obs)[1].count_nonzero() == 0


def test_conditioned_eval_uses_executed_action_and_resets_trial(tmp_path):
    from src.eval.evaluate import episode, evaluate, load_policy
    from src.models.actor_critic import ActorCriticNet

    cfg = load_config("ppo_1_1") | {"action_conditioning": True}
    model = ActorCriticNet(action_conditioning=True)
    with torch.no_grad():
        model.actor.weight.zero_()
        model.actor.bias[4] = 10.0
    path = tmp_path / "final.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, path)
    loaded, _, _ = load_policy(path)
    decision_log = []
    episode(
        loaded,
        cfg,
        "1-1",
        seed=11,
        max_noop=0,
        sticky_prob=1,
        max_steps=4,
        greedy=True,
        on_decision=decision_log.append,
    )
    assert [d.prev_action for d in decision_log] == [-1, 0, 0, 0]
    inputs = []
    hook = loaded.actor.register_forward_pre_hook(
        lambda _, args: inputs.extend(args[0][:, -7:].tolist())
    )
    evaluate(loaded, cfg, episodes=2, num_envs=1, max_steps=2, greedy=True)
    hook.remove()
    assert inputs == [[0] * 7, [0] * 4 + [1, 0, 0]] * 2


@pytest.mark.parametrize("config_name", ["ppo_1_1", "a2c_1_1"])
def test_conditioned_update_matches_behavior_log_probability(config_name):
    from src.agents.ppo import ppo_objective

    cfg = load_config(config_name) | {
        "num_envs": 3,
        "action_conditioning": True,
        "num_epochs": 1,
        "num_minibatches": 1,
    }
    trainer = PolicyTrainer(cfg, "cpu")
    with torch.no_grad():
        trainer.model.actor.weight[:, -7:] = torch.eye(7)
    vec = MixedBoundaries()
    rollout, *_ = trainer.collect(vec, frames(vec.starts), 0, 4, None)
    metrics = ppo_objective(trainer.model, rollout.finish(), 0.15, True, True)
    assert metrics["approx_kl"].item() == pytest.approx(0, abs=1e-7)
    _, _, metrics = trainer.advance(MixedBoundaries(), frames(vec.starts), 0, 12, None)
    assert metrics["approx_kl"] < 0.01
