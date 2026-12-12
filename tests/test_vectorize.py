"""Thinning, tracing and the WKT output."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import MultiLineString

from roads.vectorize import ThresholdSweep, predict_geometry, thin_mask, trace_paths


def bar(thickness: int = 5, length: int = 20, size: int = 40, value: float = 0.9, left: int = 4):
    prob = np.zeros((size, size), dtype=np.float32)
    top = (size - thickness) // 2
    prob[top : top + thickness, left : left + length] = value
    return prob


def test_thin_mask_reduces_a_thick_bar_to_one_pixel():
    skeleton = thin_mask(bar() >= 0.5)
    assert len(np.unique(np.argwhere(skeleton > 0)[:, 0])) == 1


def test_thin_mask_of_an_empty_mask_stays_empty():
    assert not thin_mask(np.zeros((9, 9), dtype=bool)).any()


def test_thin_mask_keeps_an_isolated_pixel():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 1
    assert thin_mask(mask)[2, 2] == 255


def test_trace_paths_splits_at_a_junction_and_covers_every_pixel():
    skeleton = np.zeros((7, 7), dtype=bool)
    skeleton[3, 1:6] = True
    skeleton[1:3, 3] = True
    paths = list(trace_paths(skeleton))
    assert len(paths) == 3
    covered = {pixel for path in paths for pixel in path}
    assert covered == {tuple(pixel) for pixel in np.argwhere(skeleton)}


def test_predict_geometry_returns_a_line_in_native_pixel_space():
    geometry = predict_geometry(bar(), 160, 120, 0.5)
    assert isinstance(geometry, MultiLineString)
    assert geometry.is_valid
    assert len(geometry.geoms) == 1
    minx, miny, maxx, maxy = geometry.geoms[0].bounds
    assert miny == pytest.approx(maxy)
    assert miny == pytest.approx(60, abs=3)
    assert minx >= 0 and maxx <= 160


def test_predict_geometry_is_empty_when_nothing_reaches_the_threshold():
    assert predict_geometry(bar(), 40, 40, 0.95).is_empty


def test_predict_geometry_drops_components_below_the_minimum_size():
    prob = bar(length=20, size=64, left=4)
    prob[2, 40:45] = 0.9          # a five-pixel stub, far from the bar
    kept = predict_geometry(prob, 64, 64, 0.5, min_component_px=12)
    assert len(kept.geoms) == 1
    everything = predict_geometry(prob, 64, 64, 0.5, min_component_px=1)
    assert len(everything.geoms) == 2


def test_predict_geometry_caps_the_total_vertex_count():
    geometry = predict_geometry(bar(length=30, size=40), 200, 200, 0.5, max_vertices=6)
    assert sum(len(line.coords) for line in geometry.geoms) <= 6


def test_threshold_sweep_micro_averages_over_tiles():
    sweep = ThresholdSweep((0.4, 0.8))
    sweep.update(np.array([[0.9, 0.1], [0.1, 0.1]]), np.array([[1, 0], [0, 1]]))
    sweep.update(np.array([[0.5, 0.5]]), np.array([[1, 0]]))
    scores = sweep.scores()
    assert scores[0.4] == pytest.approx(2 * 2 / (3 + 3))
    assert scores[0.8] == pytest.approx(2 * 1 / (1 + 3))


def test_threshold_sweep_handles_perfect_and_empty_predictions():
    perfect = ThresholdSweep((0.5,))
    perfect.update(np.array([[0.9, 0.1]]), np.array([[1, 0]]))
    assert perfect.scores()[0.5] == pytest.approx(1.0)
    empty = ThresholdSweep((0.5,))
    empty.update(np.array([[0.1, 0.1]]), np.array([[1, 0]]))
    assert empty.scores()[0.5] == pytest.approx(0.0)
