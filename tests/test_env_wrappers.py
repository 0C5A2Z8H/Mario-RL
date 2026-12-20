import numpy as np
import pytest

from src.envs.factory import make_env
from src.envs.wrappers import MarioRewardWrapper, SingleLifeWrapper, SkipFrameWrapper


class FrameSequence:
    """NES-like frames reuse one backing allocation, just like the native API."""

    def __init__(self, updates):
        self.updates = updates

    def reset(self, **kwargs):
        self.frame = np.zeros((2, 2, 3), np.uint8)
        self.info = {
            "x_pos": np.uint8(8),
            "time": 400,
            "score": 0,
            "life": 2,
            "flag_get": False,
            "stage_id": "1-1",
            "stage_max_x": 3161,
        }
        self.i = 0
        return self.frame, self.info.copy()

    def step(self, action):
        update = self.updates[self.i]
        self.i += 1
        self.info.update(update)
        self.frame[:] = 129 - self.i
        return self.frame, 0.0, self.info["flag_get"], False, self.info.copy()


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("shaped", (-4 - 0.1 + 1 - 15) / 10),
        ("raw", -4 - 1 - 15),
        ("pure_curiosity", 0.0),
        ("sparse", -1.5),
    ],
)
def test_unsigned_motion_life_loss_and_terminal_pool(mode, expected):
    env = FrameSequence([{"x_pos": np.uint8(4), "time": 399, "score": 50}, {"life": 1}])
    env = MarioRewardWrapper(SkipFrameWrapper(SingleLifeWrapper(env), 4), mode)
    env.reset()
    obs, reward, terminated, truncated, info = env.step(0)
    assert terminated and not truncated and obs.max() == 128
    assert reward == pytest.approx(expected)
    assert info["episode_metrics"]["max_x_pos"] == 8
    assert info["episode_metrics"]["death_cause"] == "died"


def test_no_external_signal_on_flag():
    env = MarioRewardWrapper(
        SkipFrameWrapper(
            SingleLifeWrapper(FrameSequence([{"flag_get": True, "score": 100}])), 4
        ),
        "pure_curiosity",
    )
    env.reset()
    _, reward, done, _, info = env.step(1)
    assert reward == 0.0 and done and info["episode_metrics"]["flag_get"] == 1


def test_real_stuck_budget_and_zero_trajectory():
    env = make_env(max_noop=0, max_stuck_steps=3, reward_mode="pure_curiosity")
    try:
        obs, info = env.reset(seed=9)
        assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8
        assert "raw_frame" not in info
        for i in range(3):
            _, reward, term, trunc, info = env.step(0)
            assert reward == 0.0 and not term and trunc == (i == 2)
        assert info["episode_metrics"]["episode_steps"] == 3
        assert info["episode_metrics"]["death_cause"] == "stuck"
    finally:
        env.close()


def test_real_multistage_and_rgb():
    env = make_env(stages=["1-1", "1-4"], record_rgb=True)
    try:
        for expected in ["1-1", "1-4", "1-1"]:
            _, info = env.reset()
            assert info["stage_id"] == expected and info["stage_max_x"] > 0
            assert info["raw_frame"].shape == (240, 256, 3)
            assert np.array_equal(info["raw_frame"], env.get_rgb_frame())
    finally:
        env.close()


def test_clock_death_keeps_death_penalty():
    class ClockDeath(FrameSequence):
        def step(self, action):
            obs, reward, _, trunc, info = super().step(action)
            return obs, reward, True, trunc, info

    native = ClockDeath([{"time": 0}])
    env = MarioRewardWrapper(SkipFrameWrapper(SingleLifeWrapper(native), 1), "sparse")
    env.reset()
    _, reward, term, _, info = env.step(0)
    assert term and info["died"] and reward == -1.5
    assert info["episode_metrics"]["death_cause"] == "timeout"


def test_sticky_rate_is_sampled_once_per_four_frame_decision(monkeypatch):
    from src.envs import factory

    class ActionLog(FrameSequence):
        def step(self, action):
            self.actions.append(action)
            return self.frame, 0.0, False, False, self.info.copy()

    nes = ActionLog([])
    nes.actions = []
    monkeypatch.setattr(factory, "GymCompatWrapper", lambda stage, record_rgb: nes)
    env = make_env(max_noop=0, max_stuck_steps=3000, sticky_prob=0.15)
    env.reset(seed=77)
    previous = 0
    repeats = 0
    for _ in range(2000):
        # Request a different action from the previously *executed* action.
        requested = 1 if previous == 0 else 0
        env.step(requested)
        batch = nes.actions[-4:]
        assert len(set(batch)) == 1
        executed = int(batch[0] == 0x80)
        repeats += executed == previous
        previous = executed
    assert 0.12 < repeats / 2000 < 0.18


def test_raw_mode_matches_objective_metric_and_progress_is_bounded():
    nes = FrameSequence([{"x_pos": 14}, {"flag_get": True, "stage_max_x": 12}])
    env = MarioRewardWrapper(SkipFrameWrapper(SingleLifeWrapper(nes), 4), "raw")
    env.reset()
    _, reward, _, _, info = env.step(0)
    assert info["raw_reward"] == info["episode_metrics"]["raw_return"] == reward == 6
    assert info["episode_metrics"]["stage_progress_pct"] == 100.0


@pytest.mark.parametrize("end", [1, 2, 3, 4])
@pytest.mark.parametrize("pool", [True, False])
def test_mutable_frames_pool_only_real_last_pair(end, pool):
    class NoRGBCopy(np.ndarray):
        def copy(self, *args, **kwargs):
            raise AssertionError("per-frame strided RGB allocation")

    class InPlaceFrames(FrameSequence):
        def reset(self, **kwargs):
            super().reset(**kwargs)
            self.frame = self.frame.view(NoRGBCopy)
            return self.frame, self.info.copy()

    frames = InPlaceFrames([{"flag_get": t == end} for t in range(1, 5)])
    wrapper = SkipFrameWrapper(frames, 4, pool)
    wrapper.reset()
    obs, _, term, _, _ = wrapper.step(1)
    assert term
    assert np.all(obs == (129 - end + int(pool and end > 1)))


def test_fast_pool_identical_to_original_on_real_nes_early_exits():
    options = {"max_noop": 0, "max_stuck_steps": 6}
    old = make_env(**options, fast_pool=False)
    new = make_env(**options)
    try:
        for action in (0, 1, 3, 4):
            np.testing.assert_array_equal(old.reset(seed=24)[0], new.reset(seed=24)[0])
            for _ in range(180):
                before, after = old.step(action), new.step(action)
                np.testing.assert_array_equal(before[0], after[0])
                assert before[1:] == after[1:]
                if before[2] or before[3]:
                    break
            assert before[2] or before[3]
    finally:
        old.close()
        new.close()
