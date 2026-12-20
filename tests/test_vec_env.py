import numpy as np
import pytest

from src.envs.factory import make_vec_env


@pytest.mark.parametrize("subprocess", [False, True])
def test_autoreset_and_checkpoint(subprocess):
    env = make_vec_env(2, ["1-1"], subprocess=subprocess, max_noop=0, max_stuck_steps=2)
    try:
        initial, _ = env.reset(seed=113)
        env.step([0, 0])
        state = env.state_dict()
        obs, rewards, terms, truncs, infos = env.step([0, 0])
        assert not terms.any() and truncs.all()
        assert np.array_equal(obs, initial)
        for info in infos:
            assert info["terminal_observation"].shape == (4, 84, 84)
            assert info["final_info"]["episode_metrics"]["death_cause"] == "stuck"
        env.load_state_dict(state)
        again, rew, _, done, _ = env.step([0, 0])
        np.testing.assert_array_equal(again, obs)
        np.testing.assert_array_equal(rew, rewards)
        np.testing.assert_array_equal(done, truncs)
    finally:
        env.close()


def test_worker_error_reaches_parent():
    env = make_vec_env(1, ["1-1"], subprocess=True)
    try:
        env.reset()
        with pytest.raises(RuntimeError, match="action"):
            env.step([100])
    finally:
        env.close()


def test_balanced_workers_keep_stages_through_unequal_episode_lengths():
    from src.envs.factory import TRAIN_STAGES

    env = make_vec_env(
        8,
        TRAIN_STAGES,
        subprocess=False,
        max_noop=0,
        max_stuck_steps=3,
        stage_strategy="fixed_per_worker",
    )
    try:
        _, infos = env.reset(seed=8)
        assert [item["stage_id"] for item in infos] == list(TRAIN_STAGES)
        for _ in range(3):
            _, _, _, truncs, infos = env.step([0, 3] * 4)
        assert truncs.any() and not truncs.all()
        assert [info.get("reset_info", info)["stage_id"] for info in infos] == list(
            TRAIN_STAGES
        )
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["spawn", "shm"])
def test_selected_order_async_guards_and_restore(backend):
    with make_vec_env(3, backend=backend, max_noop=0, max_stuck_steps=2) as vec:
        obs, _ = vec.reset(seed=100)
        expected = obs.copy()
        vec.step_async([0, 1, 0])
        with pytest.raises(RuntimeError, match="step_wait"):
            vec.step_selected({0: 1})
        with pytest.raises(RuntimeError, match="step_wait"):
            vec.state_dict()
        first, *_ = vec.step_wait()
        with pytest.raises(RuntimeError, match="step_async"):
            vec.step_wait()
        state = vec.state_dict()
        again = vec.step([0, 1, 0])
        held = again[-1][0]["terminal_observation"]
        terminal = held.copy()
        assert again[3].tolist() == [True, False, True]
        assert again[-1][0]["final_info"]["episode_metrics"]["death_cause"] == "stuck"
        np.testing.assert_array_equal(vec.load_state_dict(state), first)
        replayed = vec.step([0, 1, 0])
        for a, b in zip(again[:-1], replayed[:-1], strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(replayed[-1][0]["terminal_observation"], terminal)
        active = vec.reset_selected({2: 7, 0: 1})
        assert list(active) == [2, 0]
        assert vec.step_selected({}) == {}
        assert list(vec.step_selected({0: 0, 2: 0})) == [0, 2]
        last = vec.step_selected({2: 0})
        assert last[2][3] and "terminal_observation" not in last[2][-1]
        assert vec.state_dict()[1]["actions"] == [1, 1]
        assert vec.state_dict()[0]["actions"] == [0]
        with pytest.raises(IndexError):
            vec.step_selected({3: 0})
        with pytest.raises(ValueError):
            vec.step([0])
        # Keep old arrays live through several writes and a close.
        held_observations = [vec.reset(seed=i)[0] for i in range(6)]
        assert np.array_equal(held_observations[0], expected)
    np.testing.assert_array_equal(obs, expected)
    np.testing.assert_array_equal(held, terminal)


def test_shared_memory_is_used_unlinked_and_closed_after_worker_error():
    from multiprocessing.shared_memory import SharedMemory

    vec = make_vec_env(2, backend="shm", max_noop=0)
    try:
        obs, _ = vec.reset()
        name = vec.shm.name
        # Reading the mapped bytes of the returned batch must reflect a local edit.
        original = obs[0, 0, 0, 0]
        obs[0, 0, 0, 0] ^= 255
        assert vec.shm.buf[0] == obs[0, 0, 0, 0]
        obs[0, 0, 0, 0] = original
        processes = list(vec.processes)
        del obs
        with pytest.raises(RuntimeError, match="action"):
            vec.step([0, 100])
    finally:
        vec.close()
        vec.close()
    assert all(not p.is_alive() for p in processes)
    assert vec.shm.buf is None
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=name)


def test_shm_matches_spawn_bytes_across_sticky_reset_and_selected_slots():
    kwargs = {
        "stages": ["1-1", "1-2"],
        "sticky_prob": 0.4,
        "max_stuck_steps": 3,
        "width": 55,
        "height": 62,
        "num_stack": 2,
    }
    with (
        make_vec_env(2, backend="spawn", **kwargs) as ref,
        make_vec_env(2, backend="shm", **kwargs) as shm,
    ):
        np.testing.assert_array_equal(ref.reset(seed=5)[0], shm.reset(seed=5)[0])
        for actions in [[0, 1]] * 7 + [[4, 3]] * 3:
            old, new = ref.step(actions), shm.step(actions)
            for a, b in zip(old[:-1], new[:-1], strict=True):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(old[-1], new[-1], strict=True):
                np.testing.assert_array_equal(
                    a.pop("terminal_observation", None),
                    b.pop("terminal_observation", None),
                )
                assert a == b
        assert ref.state_dict() == shm.state_dict()
        for vec in (ref, shm):
            vec.reset_selected({1: 66})
        np.testing.assert_array_equal(
            ref.step_selected({1: 1})[1][0], shm.step_selected({1: 1})[1][0]
        )


def test_invalid_backend_rejected():
    with pytest.raises(ValueError, match="backend"):
        make_vec_env(1, backend="other")


def test_trainer_can_hold_rollout_start_and_successor_without_host_copy():
    with make_vec_env(1, backend="shm") as vec:
        start, _ = vec.reset()
        current, *_ = vec.step([1])
        successor, *_ = vec.step([1])
        arena = np.ndarray((vec.shm.size,), np.uint8, vec.shm.buf)
        assert all(np.shares_memory(a, arena) for a in (start, current, successor))
        del arena


def test_posix_shm_name_is_removed_before_first_step():
    import os
    from multiprocessing.shared_memory import SharedMemory

    if os.name != "posix":
        pytest.skip("POSIX unlink while mapped")
    with make_vec_env(1, backend="shm") as vec:
        # A hard-killed process group must leave no persistent name in /dev/shm.
        with pytest.raises(FileNotFoundError):
            external = SharedMemory(vec.shm.name)
            external.close()
        vec.reset()
        obs, *_ = vec.step([1])
        assert obs.shape == (1, 4, 84, 84)


class RendezvousEnv:
    """No declared observation space. Both workers must enter step before it returns."""

    def __init__(self, barrier):
        self.barrier = barrier

    def reset(self, seed=None, options=None):
        self.count = int(seed)
        return np.array([self.count], np.uint8), {}

    def step(self, action):
        self.barrier.wait(timeout=15)
        self.count += action
        return np.array([self.count], np.uint8), 1.0, False, False, {}

    def close(self):
        pass


@pytest.mark.parametrize("kind", ["spawn", "shm"])
def test_workers_really_overlap_and_shape_can_be_learned_at_reset(kind):
    from functools import partial
    from multiprocessing import get_context

    from src.envs.vec_env import SharedMemoryVecEnv, SubprocVecEnv

    barrier = get_context("spawn").Barrier(3)
    cls = SharedMemoryVecEnv if kind == "shm" else SubprocVecEnv
    with cls([partial(RendezvousEnv, barrier)] * 2, seed=31) as vec:
        np.testing.assert_array_equal(vec.reset()[0], [[31], [32]])
        vec.step_async([2, 5])
        barrier.wait(timeout=15)
        np.testing.assert_array_equal(vec.step_wait()[0], [[33], [37]])
        if kind == "shm":
            assert vec.shm.size == 10


def fail_construction():
    raise ValueError("intentional constructor failure")


def test_shared_constructor_error_closes_partial_pool():
    from src.envs.vec_env import SharedMemoryVecEnv

    with pytest.raises(RuntimeError, match="intentional constructor failure"):
        SharedMemoryVecEnv([fail_construction])


def test_shared_worker_can_close_with_pending_request():
    from multiprocessing.shared_memory import SharedMemory

    with make_vec_env(1, backend="shm") as vec:
        obs, _ = vec.reset(seed=4)
        process, name, mapping = vec.processes[0], vec.shm.name, vec.shm
        initial = obs.copy()
        vec.step_async([3])
    assert not process.is_alive()
    np.testing.assert_array_equal(obs, initial)
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=name)
    del obs
    assert mapping.buf is None
