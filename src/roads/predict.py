"""Write a Zindi submission from one or more checkpoints: ``python -m roads predict --help``."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from shapely import from_wkt, to_wkt

from roads.config import TrainConfig
from roads.data import RoadTiles, locate_competition_dir, read_csv
from roads.inference import tta_prob
from roads.model import build_model
from roads.vectorize import predict_geometry


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-c", "--checkpoint", type=Path, action="append", required=True,
                        help="repeat to average the probability maps of several models")
    parser.add_argument("-d", "--data-dir", type=Path, help="folder holding SampleSubmission.csv")
    parser.add_argument("-o", "--out", type=Path, default=Path("submission.csv"))
    parser.add_argument(
        "-m", "--metrics", type=Path, help="metrics.json to take the threshold from"
    )
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--size", type=int, default=TrainConfig.size)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--encoder", default=TrainConfig.encoder)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.set_defaults(func=run)


def resolve_threshold(args: argparse.Namespace) -> float:
    if args.metrics:
        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
        return float(metrics["threshold"])
    return args.threshold


def run(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    threshold = resolve_threshold(args)
    data_dir = Path(args.data_dir) if args.data_dir else locate_competition_dir()
    sample = read_csv(data_dir / "SampleSubmission.csv")
    sample_ids = [row["ID"] for row in sample]

    models = []
    for checkpoint in args.checkpoint:
        model = build_model(args.encoder, encoder_weights=None, device=device)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        models.append(model)
    print(f"{len(models)} checkpoint(s), threshold {threshold}, device {device}", flush=True)

    loader = torch.utils.data.DataLoader(
        RoadTiles(sample, data_dir, args.size), batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    rows, non_empty = [], 0
    started = time.time()
    with torch.inference_mode():
        for x, ids, widths, heights in loader:
            stacked = torch.stack([tta_prob(model, x, device)[:, 0] for model in models])
            probs = stacked.mean(0).numpy()
            for prob, tile_id, width, height in zip(probs, ids, widths, heights, strict=True):
                geometry = predict_geometry(prob, int(width), int(height), threshold)
                if not geometry.is_empty:
                    non_empty += 1
                rows.append([tile_id, to_wkt(geometry, rounding_precision=3), ""])
    print(f"predicted {len(rows)} tiles ({non_empty} non-empty) in {time.time() - started:.0f}s",
          flush=True)

    if [row[0] for row in rows] != sample_ids:
        raise RuntimeError("ID order does not match SampleSubmission.csv")
    for row in rows:
        geometry = from_wkt(row[1])
        if geometry.geom_type != "MultiLineString" or not geometry.is_valid:
            raise RuntimeError(f"invalid geometry for tile {row[0]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "geometry", "metres_per_pixel"])
        writer.writerows(rows)
    print(f"wrote {out} ({non_empty} non-empty of {len(rows)})", flush=True)
    return 0
