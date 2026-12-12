"""Segmentation model, loss and builder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions with batch norm and ReLU, as used in the U-Net."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(True),
    )


class UNet(nn.Module):
    """Small from-scratch U-Net (three down blocks and a bottleneck).

    Kept from the early experiments: the competition runs used a pretrained
    ResNet-101 encoder through :func:`build_model` instead, but this class is
    useful for CPU smoke tests and for ablation work without a download.
    """

    def __init__(self, widths: tuple[int, int, int, int] = (48, 96, 192, 384)) -> None:
        super().__init__()
        a, b, c, d = widths
        self.e1, self.e2, self.e3 = conv_block(3, a), conv_block(a, b), conv_block(b, c)
        self.bot = conv_block(c, d)
        self.d3, self.d2, self.d1 = conv_block(d + c, c), conv_block(c + b, b), conv_block(b + a, a)
        self.out = nn.Conv2d(a, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.e1(x)
        f2 = self.e2(F.max_pool2d(f1, 2))
        f3 = self.e3(F.max_pool2d(f2, 2))
        m = self.bot(F.max_pool2d(f3, 2))
        u = F.interpolate(m, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d3(torch.cat((u, f3), 1))
        u = F.interpolate(u, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d2(torch.cat((u, f2), 1))
        u = F.interpolate(u, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(self.d1(torch.cat((u, f1), 1)))


def seg_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Binary cross entropy plus soft Dice, averaged over the batch."""
    prob = logits.sigmoid()
    axes = (1, 2, 3)
    inter = (prob * targets).sum(dim=axes)
    total = prob.sum(dim=axes) + targets.sum(dim=axes)
    dice = (2 * inter + 1) / (total + 1)
    return F.binary_cross_entropy_with_logits(logits, targets) + 1 - dice.mean()


def build_model(
    encoder: str = "resnet101",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
    device: torch.device | str | None = None,
) -> nn.Module:
    """U-Net from ``segmentation_models_pytorch`` with a pretrained encoder.

    The import is deferred so the rest of the package (data, vectorising,
    tests) works without the heavy dependency installed.
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:  # pragma: no cover - exercised only without smp
        raise ImportError(
            "build_model needs segmentation-models-pytorch: pip install -r requirements.txt"
        ) from exc
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,
    )
    if device is not None:
        model = model.to(device)
    return model
