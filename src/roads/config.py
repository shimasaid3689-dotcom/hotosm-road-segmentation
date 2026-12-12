"""Settings for the training run and for vectorising a mask into lines.

The defaults reproduce the run that scored 0.48283 public on the HOTOSM
African Highway Segmentation challenge: seed 42, ResNet-101 encoder, 512 px
tiles, 12 epochs, 5 px line rasterisation, 12 px minimum component, 4096
vertices per tile. Override them with the CLI flags rather than editing here.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VectorizeConfig:
    """How a probability map becomes WKT centre lines."""

    thresholds: tuple[float, ...] = (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)
    min_component_px: int = 12
    max_vertices: int = 4096
    simplify_tolerance: float = 0.6
    rounding_precision: int = 3


@dataclass(frozen=True)
class TrainConfig:
    """Everything that shapes one training run."""

    seed: int = 42
    size: int = 512
    batch_size: int = 4
    epochs: int = 12
    lr: float = 3e-4
    weight_decay: float = 1e-4
    encoder: str = "resnet101"
    encoder_weights: str | None = "imagenet"
    val_fraction: float = 0.1
    val_split_seed: int = 42
    line_width_px: int = 5
    external_repeat: int = 3
    num_workers: int = 2
    time_guard_seconds: int = 29_000
    vectorize: VectorizeConfig = field(default_factory=VectorizeConfig)
