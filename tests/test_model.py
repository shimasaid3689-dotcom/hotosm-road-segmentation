"""Model shapes and the BCE plus Dice loss."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from roads.model import UNet, build_model, conv_block, seg_loss


def test_conv_block_keeps_the_spatial_size():
    block = conv_block(3, 8)
    assert block(torch.zeros(1, 3, 12, 12)).shape == (1, 8, 12, 12)


def test_unet_forward_shape():
    model = UNet(widths=(4, 8, 16, 32))
    assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 1, 64, 64)


def test_unet_output_depends_on_its_input():
    model = UNet(widths=(4, 8, 16, 32)).eval()
    with torch.inference_mode():
        first = model(torch.zeros(1, 3, 64, 64))
        second = model(torch.ones(1, 3, 64, 64))
    assert not torch.allclose(first, second)


def test_seg_loss_is_lower_for_correct_logits():
    targets = torch.zeros(1, 1, 8, 8)
    targets[0, 0, 3:5, :] = 1
    good = seg_loss(torch.where(targets > 0, 8.0, -8.0), targets)
    bad = seg_loss(torch.where(targets > 0, -8.0, 8.0), targets)
    assert good < bad


def test_seg_loss_equals_bce_plus_dice():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 8, 8)
    targets = (torch.rand(2, 1, 8, 8) > 0.7).float()
    prob = logits.sigmoid()
    axes = (1, 2, 3)
    inter = (prob * targets).sum(dim=axes)
    total = prob.sum(dim=axes) + targets.sum(dim=axes)
    dice = ((2 * inter + 1) / (total + 1)).mean()
    expected = F.binary_cross_entropy_with_logits(logits, targets) + 1 - dice
    assert seg_loss(logits, targets).item() == pytest.approx(expected.item(), rel=1e-6)


def test_build_model_returns_a_single_channel_unet():
    pytest.importorskip("segmentation_models_pytorch")
    model = build_model("resnet18", encoder_weights=None)
    assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 1, 64, 64)
