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
