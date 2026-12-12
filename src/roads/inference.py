"""Test-time augmentation and tiled prediction."""

from __future__ import annotations

import torch


@torch.inference_mode()
def tta_prob(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Average the sigmoid probabilities of four flips/rotations.

    Identity, horizontal flip, 90-degree rotation, and both together. Averaging
    before thresholding is what stops thin roads from flickering between one
    and two lines.
    """
    x = x.to(device)
    rotated = torch.rot90(x, 1, (2, 3))
    prob = model(x).sigmoid()
    prob = prob + model(x.flip(3)).sigmoid().flip(3)
    prob = prob + torch.rot90(model(rotated).sigmoid(), 3, (2, 3))
    prob = prob + torch.rot90(model(rotated.flip(3)).sigmoid().flip(3), 3, (2, 3))
    return (prob / 4).cpu()
