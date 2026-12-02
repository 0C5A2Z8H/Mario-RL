import numpy as np
import pytest
import torch

from src.buffers.replay_buffer import (
    NStepAccumulator,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    SumTree,
    Transition,
)
from src.buffers.rollout_buffer import RolloutBuffer, compute_gae


def image(i):
    return np.full((4, 84, 84), i, np.uint8)


def test_nstep_stops_at_episode_boundaries():
    acc = NStepAccumulator(2, 3, 0.5)
    assert not acc.add(0, image(1), 0, 2, image(2), False, False)
    assert not acc.add(1, image(9), 1, 9, image(10), False, False)
    resumed = NStepAccumulator(2, 3, 0.5)
    resumed.load_state_dict(acc.state_dict())
    transitions = resumed.add(0, image(2), 1, 4, image(3), False, True)
    assert [t.reward for t in transitions] == [4, 4]
    assert [t.discount for t in transitions] == [0.25, 0.5]
    assert all(t.next_obs[0, 0, 0] == 3 for t in transitions)
    assert resumed.add(0, image(77), 1, 8, image(78), True, False)[0].discount == 0
    assert resumed.add(1, image(10), 1, 2, image(11), True, False)[0].reward == 10


def test_gae_terminal_value_and_trace_masks_are_distinct():
    # t0 truncated, t1 belongs to a new episode, t2 terminal.
    values = torch.tensor([[2.0], [3.0], [4.0]])
    reward = torch.tensor([[1.0], [2.0], [7.0]])
    next_v = torch.tensor([[10.0], [4.0], [99.0]])
    terminated = torch.tensor([[False], [False], [True]])
    truncated = torch.tensor([[True], [False], [False]])
    advantage, returns = compute_gae(
        reward, values, next_v, terminated, truncated, 0.5, 0.8
    )
    torch.testing.assert_close(advantage.flatten(), torch.tensor([4.0, 2.2, 3.0]))
    torch.testing.assert_close(returns.flatten(), torch.tensor([6.0, 5.2, 7.0]))


def test_rollout_flatten_order_and_source_ownership():
    buf = RolloutBuffer()
    obs = np.stack([image(5), image(6)])
    buf.add(
        obs,
        [0, 1],
        [2, 1],
        [0, 0],
        [-1.0, -1.0],
        [0, 0],
        [True, True],
        [False, False],
        obs,
    )
    obs.fill(99)
    batch = buf.finish()
    assert batch["obs"][:, 0, 0, 0].tolist() == [5, 6]
    assert batch["returns"].tolist() == [2, 1]
    assert batch["next_obs"].dtype == torch.uint8


@pytest.mark.parametrize("replay_type", [ReplayBuffer, PrioritizedReplayBuffer])
def test_ring_and_rng_resume(replay_type):
    replay = replay_type(3, seed=19)
    for i in range(10):
        replay.add(Transition(image(i), i % 7, float(i), image(i + 1), 0.99))
    assert len(replay) == 3
    clone = replay_type(3, seed=1)
    clone.load_state_dict(replay.state_dict())
    batch = replay.sample(100)
    restored = clone.sample(100)
    for field in batch:
        np.testing.assert_array_equal(batch[field], restored[field])
    assert set(batch["rewards"]) == {7, 8, 9}
    np.testing.assert_array_equal(batch["obs"][:, 0, 0, 0], batch["rewards"])
    np.testing.assert_array_equal(batch["next_obs"][:, 0, 0, 0], batch["rewards"] + 1)


def test_per_probabilities_weights_and_prefix_boundaries():
    tree = SumTree(3)
    for i, p in enumerate([1.0, 2.0, 3.0]):
        tree.update(i, p)
    assert tree.total == 6
    assert [tree.find(x) for x in [0, 1, 3, 5.99]] == [0, 1, 2, 2]
    replay = PrioritizedReplayBuffer(3, seed=17, alpha=1.0, epsilon=1.0e-6)
    for i in range(3):
        replay.add(Transition(image(i), i, float(i), image(i + 1), 1.0))
    replay.update_priorities([0, 1, 2], [1.0, 4.0, 5.0])
    batch = replay.sample(400, beta=1.0)
    np.testing.assert_allclose(
        np.bincount(batch["indices"]) / 400, [0.1, 0.4, 0.5], atol=0.02
    )
    np.testing.assert_allclose(
        batch["weights"], 1 / np.array([1.0, 4.0, 5.0])[batch["indices"]], atol=1.0e-6
    )


def test_shared_frames_survive_checkpoint_and_eviction(tmp_path):
    rng = np.random.default_rng(5)
    acc = NStepAccumulator(1, 3, 0.99)
    replay = PrioritizedReplayBuffer(64, seed=11)
    stack = rng.integers(256, size=(4, 84, 84), dtype=np.uint8)
    for step in range(3 * replay.capacity):
        new_frame = rng.integers(256, size=(1, 84, 84), dtype=np.uint8)
        following = np.concatenate((stack[1:], new_frame))
        for item in acc.add(0, stack, step % 7, step, following, False, False):
            replay.add(item)
        stack = following
    # Current stack spans 4 frames, endpoint starts three frames later.
    assert replay.frame_count == len(replay) + 6
    checkpoint = tmp_path / "latest.pt"
    torch.save({"replay": replay.state_dict(), "window": acc.state_dict()}, checkpoint)
    saved = torch.load(checkpoint, weights_only=False)
    restored = PrioritizedReplayBuffer(1)
    restored.load_state_dict(saved["replay"])
    resumed_acc = NStepAccumulator(1, 1, 0.5)
    resumed_acc.load_state_dict(saved["window"])
    for original, clone in zip(
        acc.add(0, stack, 6, 110, stack, False, True),
        resumed_acc.add(0, stack, 6, 110, stack, False, True),
        strict=True,
    ):
        replay.add(original)
        restored.add(clone)
    assert replay.frame_count == restored.frame_count
    batch = replay.sample(32, beta=0.7)
    clone_batch = restored.sample(32, beta=0.7)
    for key in batch:
        np.testing.assert_array_equal(batch[key], clone_batch[key])


def test_rejected_transition_does_not_leak_interned_frames():
    replay = ReplayBuffer(4)
    replay.add(Transition(image(1), 0, 0.0, image(2), 1.0))
    before = replay.frame_count
    with pytest.raises(ValueError):
        replay.add(Transition(image(3), 0, 0.0, image(4).astype(np.float32), 1.0))
    assert replay.frame_count == before
    with pytest.raises(ValueError):
        replay.add(Transition(image(5)[:2], 0, 0.0, image(6)[:2], 1.0))
    assert len(replay) == 1


def test_prefix_rounding_skips_padding_in_partially_filled_tree():
    tree = SumTree(8)
    for index, mass in enumerate(
        [
            60842.34992819713,
            6.230777567174716e-12,
            111088748.4648333,
            2598641.5303292186,
            303652528.15007126,
        ]
    ):
        tree.update(index, mass)
    # Rounding in the subtraction can turn this into the right subtree's exact total.
    for mass in (
        np.nextafter(tree.total, 0),
        tree.total,
        np.nextafter(tree.total, np.inf),
    ):
        assert tree.find(mass) == 4
    half = SumTree(8)
    for index in range(4):
        half.update(index, 1.0)
    assert half.find(half.total) == 3


def test_replay_checkpoint_stores_only_used_dense_tensor_prefixes(tmp_path):
    replay = ReplayBuffer(200_000, seed=32)
    replay.add(Transition(image(2), 3, 1.0, image(3), 0.99))
    state = replay.state_dict()
    assert state["frames"].dtype == torch.uint8
    assert state["frames"].shape == (2, 84, 84)
    path = tmp_path / "replay.pt"
    torch.save(state, path)
    assert path.stat().st_size < 64 * 1024
    restored = ReplayBuffer(3)
    restored.load_state_dict(torch.load(path, mmap=True))
    actual = restored.sample(8)
    for key, value in replay.sample(8).items():
        np.testing.assert_array_equal(value, actual[key])


def test_legacy_per_checkpoint_preserves_slots_priorities_and_rng():
    old_rng = np.random.default_rng(99)
    old = {
        "capacity": 2,
        "cursor": 1,
        "frame_shape": (84, 84),
        "rng": old_rng.bit_generator.state,
        "rows": [
            (
                tuple(x.tobytes() for x in image(i)),
                tuple(x.tobytes() for x in image(i + 1)),
                i,
                float(i),
                0.99,
            )
            for i in (3, 2)
        ],
        "alpha": 1.0,
        "epsilon": 0.01,
        "max_priority": 5.0,
        "sums": np.array([0.0, 7.0, 2.0, 5.0]),
        "minima": np.array([np.inf, 2.0, 2.0, 5.0]),
    }
    replay = PrioritizedReplayBuffer(1)
    replay.load_state_dict(old)
    expected = (np.arange(20) + old_rng.random(20)) * 7 / 20 >= 2
    batch = replay.sample(20, beta=1.0)
    np.testing.assert_array_equal(batch["indices"], expected)
    np.testing.assert_allclose(batch["weights"], np.where(expected, 0.4, 1.0))
    np.testing.assert_array_equal(
        batch["next_obs"][:, 0, 0, 0], np.where(expected, 3, 4)
    )
    replay.add(Transition(image(5), 5, 5.0, image(6), 1.0))
    assert set(replay.sample(40)["actions"]) == {3, 5}


def test_frame_pool_growth_collisions_and_resume_ownership(monkeypatch):
    import src.buffers.replay_buffer as module

    monkeypatch.setattr(module, "crc32", lambda frame: 7)
    replay = ReplayBuffer(6, seed=17)

    def item(i):
        a = np.arange(i * 8, i * 8 + 8, dtype=np.uint8).reshape(8, 1, 1)
        return Transition(a[:4], i, 0.0, a[4:], 1.0)

    for i in range(6):
        replay.add(item(i))
    assert replay.frame_count == 48
    checkpoint = replay.state_dict()
    restored = ReplayBuffer(1)
    restored.load_state_dict(checkpoint)
    restored.add(item(8))
    x = replay.sample(60)
    np.testing.assert_array_equal(x["next_obs"][:, 3, 0, 0], x["actions"] * 8 + 7)
    assert set(x["actions"]) == set(range(6))
    x = restored.sample(60)
    np.testing.assert_array_equal(x["next_obs"][:, 3, 0, 0], x["actions"] * 8 + 7)
    assert set(x["actions"]) == {1, 2, 3, 4, 5, 8}
