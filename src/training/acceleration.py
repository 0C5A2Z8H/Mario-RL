"""Opt-in training precision and compilation, independent of checkpoint format."""

from contextlib import nullcontext

import torch


def configure_acceleration(config, device, *models):
    amp = config.get("amp_bf16", False)
    compile_model = config.get("compile_model", False)
    if amp and (
        torch.device(device).type != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("amp_bf16 requires CUDA with BF16 support")
    fast = amp or compile_model
    torch.use_deterministic_algorithms(not fast)
    torch.backends.cudnn.benchmark = fast
    if compile_model:
        for model in models:
            # nn.Module.compile uses torch.compile in place, keeping state_dict keys.
            model.compile()
    return amp


def autocast(enabled):
    return torch.autocast("cuda", dtype=torch.bfloat16) if enabled else nullcontext()
