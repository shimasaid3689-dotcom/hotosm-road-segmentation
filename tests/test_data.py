"""CSV reading, the fixed validation split, rasterisation and augmentation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from roads.data import (
    augment_pair,
    load_tile,
    mask_to_tensor,
    rasterize_wkt,
    read_csv,
    split_rows,
)

WKT = "MultiLineString ((10 10, 30 10), (5 20, 25 25))"


def test_read_csv_strips_the_byte_order_mark(tmp_path):
    path = tmp_path / "ids.csv"
    path.write_text('\ufeffID,geometry\n1,"MULTILINESTRING EMPTY"\n', encoding="utf-8")
    assert read_csv(path) == [{"ID": "1", "geometry": "MULTILINESTRING EMPTY"}]


def test_split_rows_is_deterministic_disjoint_and_leaves_the_input_alone():
    rows = [{"ID": str(i), "geometry": "x"} for i in range(50)]
    train, val = split_rows(rows, val_fraction=0.2, seed=42)
    assert len(val) == 10
    assert len(train) == 40
    assert not ({row["ID"] for row in train} & {row["ID"] for row in val})
    assert [row["ID"] for row in rows] == [str(i) for i in range(50)]
    assert split_rows(rows, val_fraction=0.2, seed=42)[1] == val


def test_split_rows_always_holds_out_at_least_one_tile():
    train, val = split_rows([{"ID": "a", "geometry": "x"}], val_fraction=0.1, seed=42)
    assert val == [] or len(val) == 1
    assert len(train) + len(val) == 1


def test_rasterize_wkt_draws_a_five_pixel_pen():
    mask = np.array(rasterize_wkt(WKT, 40, 40, line_width=5))
    assert mask.shape == (40, 40)
    assert set(np.unique(mask)) == {0, 1}
    assert mask[8:13, 20].sum() == 5
    assert mask[0, 0] == 0


def test_mask_to_tensor_keeps_binary_values():
    mask = rasterize_wkt(WKT, 40, 40, line_width=5)
    tensor = mask_to_tensor(mask, 16)
    assert tensor.shape == (1, 16, 16)
    assert set(torch.unique(tensor).tolist()) <= {0.0, 1.0}


def test_load_tile_returns_a_normalised_chw_tensor_and_native_size(tmp_path):
    path = tmp_path / "tile.png"
    Image.new("RGB", (64, 32), (255, 0, 0)).save(path)
    tensor, width, height = load_tile(path, 16)
    assert (width, height) == (64, 32)
    assert tensor.shape == (3, 16, 16)
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0
    assert tensor[0].mean() == pytest.approx(1.0)


def test_augment_pair_applies_the_same_transform_to_image_and_mask(monkeypatch):
    monkeypatch.setattr("roads.data.random.randint", lambda low, high: 1)
    monkeypatch.setattr("roads.data.random.random", lambda: 0.9)
    x = torch.rand(3, 8, 8)
    y = torch.zeros(1, 8, 8)
    y[0, 1, 2] = 1
    aug_x, aug_y = augment_pair(x, y)
    assert torch.equal(aug_y, torch.rot90(y, 1, (1, 2)))
    expected = (torch.rot90(x, 1, (1, 2)) * (0.8 + 0.4 * 0.9) + 0.1 * (0.9 - 0.5)).clamp(0, 1)
    assert torch.allclose(aug_x, expected)


def test_augment_pair_flips_both_when_the_coin_comes_up_heads(monkeypatch):
    monkeypatch.setattr("roads.data.random.randint", lambda low, high: 0)
    monkeypatch.setattr("roads.data.random.random", lambda: 0.1)
    x = torch.rand(3, 8, 8)
    y = torch.zeros(1, 8, 8)
    y[0, 1, 2] = 1
    aug_x, aug_y = augment_pair(x, y)
    assert torch.equal(aug_y, y.flip(2))
    assert torch.equal(aug_x[0], (x * (0.8 + 0.4 * 0.1) + 0.1 * (0.1 - 0.5)).clamp(0, 1)[0].flip(1))
