"""Train and predict on a handful of synthetic tiles, on CPU, without downloads."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from shapely import from_wkt

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("segmentation_models_pytorch")


def make_dataset(root: Path, tiles: int = 4) -> list[str]:
    (root / "images").mkdir(parents=True)
    ids = []
    for index in range(tiles):
        Image.new("RGB", (64, 64), (30, 50, 30)).save(root / "images" / f"tile{index}.png")
        ids.append(f"tile{index}")
    with (root / "Train.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "geometry"])
        for tile_id in ids:
            writer.writerow([tile_id, "MultiLineString ((8 8, 56 56))"])
    with (root / "SampleSubmission.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "geometry", "metres_per_pixel"])
        for tile_id in ids:
            writer.writerow([tile_id, "", ""])
    return ids


def run(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return subprocess.run(
        [sys.executable, "-m", "roads", *args], capture_output=True, text=True, env=env, cwd=ROOT
    )


def test_train_then_predict_produces_a_valid_submission(tmp_path):
    ids = make_dataset(tmp_path / "data")
    out_dir = tmp_path / "run"
    train = run(
        "train",
        "--data-dir", str(tmp_path / "data"),
        "--out-dir", str(out_dir),
        "--no-external",
        "--epochs", "1",
        "--size", "64",
        "--batch-size", "1",
        "--limit-train", "2",
        "--num-workers", "0",
        "--encoder", "resnet18",
        "--encoder-weights", "none",
    )
    assert train.returncode == 0, train.stderr
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "metrics.json").exists()

    submission = tmp_path / "submission.csv"
    predict = run(
        "predict",
        "--data-dir", str(tmp_path / "data"),
        "--checkpoint", str(out_dir / "best.pt"),
        "--checkpoint", str(out_dir / "last.pt"),
        "--metrics", str(out_dir / "metrics.json"),
        "--out", str(submission),
        "--size", "64",
        "--batch-size", "1",
        "--num-workers", "0",
        "--encoder", "resnet18",
    )
    assert predict.returncode == 0, predict.stderr
    with submission.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["ID"] for row in rows] == ids
    for row in rows:
        geometry = from_wkt(row["geometry"])
        assert geometry.geom_type == "MultiLineString"
        assert geometry.is_valid
