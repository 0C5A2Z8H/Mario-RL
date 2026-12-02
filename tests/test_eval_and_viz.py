import imageio.v2 as imageio
import numpy as np
import pytest
import torch

from src.analysis.saliency import grad_cam
from src.eval.evaluate import discounted_returns
from src.eval.video_recorder import compose_grid, encode
from src.models.actor_critic import ActorCriticNet


def test_discounted_mc_targets():
    np.testing.assert_allclose(discounted_returns([1, 2, -2], 0.5), [1.5, 1, -2])


def test_grid_uses_last_frame_of_short_clip():
    dark = np.zeros((24, 32, 3), dtype=np.uint8)
    bright = np.full_like(dark, 255)
    result = list(compose_grid([[dark, bright], [bright], [dark], [bright]]))
    assert len(result) == 2
    np.testing.assert_array_equal(result[-1][:24, 32:], bright)


def test_headless_encode(tmp_path):
    rng = np.random.default_rng(4)
    frames = rng.integers(0, 256, size=(6, 32, 32, 3), dtype=np.uint8)
    mp4, gif = tmp_path / "clip.mp4", tmp_path / "clip.gif"
    encode(iter(frames), mp4, gif)
    with imageio.get_reader(mp4) as reader:
        assert reader.count_frames() == len(frames)
        assert reader.get_data(0).shape == frames[0].shape
    assert 0 < gif.stat().st_size < 5_000_000


@pytest.mark.parametrize("backbone", ["nature", "impala"])
def test_action_gradcam(backbone):
    torch.manual_seed(450)
    model = ActorCriticNet(backbone=backbone)
    obs = np.random.default_rng(4).integers(0, 256, (4, 84, 84), dtype=np.uint8)
    cam = grad_cam(model, obs, action=1)
    assert cam.shape == (84, 84)
    assert 0 <= cam.min() < cam.max() <= 1
    assert all(p.grad is None for p in model.parameters())
    assert model.training
    assert torch.is_grad_enabled()
