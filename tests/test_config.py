"""The defaults are part of the contract: they describe the run that was submitted."""

from __future__ import annotations

import dataclasses

import pytest

from roads.config import TrainConfig, VectorizeConfig


def test_train_defaults_match_the_submitted_run():
    cfg = TrainConfig()
    assert cfg.seed == 42
    assert cfg.size == 512
    assert cfg.batch_size == 4
    assert cfg.epochs == 12
    assert cfg.lr == pytest.approx(3e-4)
    assert cfg.encoder == "resnet101"
    assert cfg.encoder_weights == "imagenet"
    assert cfg.line_width_px == 5
    assert cfg.external_repeat == 3


def test_vectorize_defaults_match_the_submitted_run():
    cfg = VectorizeConfig()
    assert cfg.thresholds == (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)
    assert cfg.min_component_px == 12
    assert cfg.max_vertices == 4096
    assert cfg.simplify_tolerance == pytest.approx(0.6)


def test_configs_are_frozen():
    cfg = TrainConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 7
