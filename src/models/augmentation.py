"""Integer RAD / DrQ translations, keeping the four NES frames aligned."""

import torch
from torch import nn


class RandomShiftAug(nn.Module):
    def __init__(self, pad=4):
        super().__init__()
        if not isinstance(pad, int) or pad < 0:
            raise ValueError("random_shift_pad must be a non-negative integer")
        self.pad = pad

    def forward(self, obs):
        if self.pad == 0:
            return obs
        n, c, h, w = obs.shape
        shifts = torch.randint(-self.pad, self.pad + 1, (n, 2, 1), device=obs.device)
        # Clamping the crop's source coordinates exactly implements replicate
        # padding without materializing a larger image or interpolating uint8.
        y = (torch.arange(h, device=obs.device) + shifts[:, 0]).clamp_(0, h - 1)
        x = (torch.arange(w, device=obs.device) + shifts[:, 1]).clamp_(0, w - 1)
        pixels = y[:, :, None] * w + x[:, None, :]
        indices = pixels.view(n, 1, h * w).expand(-1, c, -1)
        return obs.flatten(2).gather(2, indices).reshape(n, c, h, w)
