import numpy as np
import pytest
import torch

from src.envs.factory import make_vec_env
from src.training.train_dqn import DQNTrainer
from src.training.train_onpolicy import PolicyTrainer
from src.training.utils import load_config


@pytest.mark.parametrize(
    "config,cls", [("dqn_double", DQNTrainer), ("ppo_1_1", PolicyTrainer)]
)
def test_amp_requires_cuda_and_defaults_are_reproducible(config, cls):
    cfg = load_config(config)
    with pytest.raises(ValueError, match="CUDA"):
        cls(cfg | {"amp_bf16": True}, "cpu")
    cls(cfg, "cpu")
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.benchmark


@pytest.mark.parametrize(
    "config,cls", [("dqn_double", DQNTrainer), ("ppo_1_1", PolicyTrainer)]
)
def test_compile_switch_preserves_portable_state_dict(config, cls):
    cfg = load_config(config)
    original = cls(cfg, "cpu")
    accelerated = cls(cfg | {"compile_model": True}, "cpu")
    assert accelerated.model._compiled_call_impl is not None
    assert not torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.benchmark
    original.model.load_state_dict(accelerated.model.state_dict())
    cls(cfg, "cpu")
    assert torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize(
    "config,cls",
    [
        ("dqn_double", DQNTrainer),
        ("ppo_1_1", PolicyTrainer),
        ("a2c_1_1", PolicyTrainer),
    ],
)
def test_cuda_bfloat16_forward_and_optimizer(config, cls):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA with BF16 support")
    cfg = load_config(config) | {
        "amp_bf16": True,
        "num_envs": 2,
        "rollout_steps": 2,
        "num_epochs": 1,
        "num_minibatches": 1,
        "buffer_size": 8,
        "env_steps_per_update": 2,
        "batch_size": 2,
        "learning_starts": 2,
        "epsilon_start": 0.0,
        "epsilon_end": 0.0,
    }
    trainer = cls(cfg, "cuda")
    dtypes = []
    hook = trainer.model.encoder.convolutions[0].register_forward_hook(
        lambda _, inputs, output: dtypes.append(output.dtype)
    )
    before = next(trainer.model.parameters()).detach().clone()
    with make_vec_env(2, backend="dummy") as vec:
        obs, _ = vec.reset()
        _, _, metrics = trainer.advance(vec, obs, 0, 4, None)
    hook.remove()
    assert len(dtypes) > 1 and set(dtypes) == {torch.bfloat16}
    assert np.all(np.isfinite(list(metrics.values())))
    assert not torch.equal(before, next(trainer.model.parameters()))
    cls(cfg | {"amp_bf16": False}, "cpu")
