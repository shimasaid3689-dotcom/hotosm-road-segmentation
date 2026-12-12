"""Train a U-Net on the HOTOSM tiles: ``python -m roads train --help``."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from roads.config import TrainConfig
from roads.data import (
    ExtTiles,
    RoadTiles,
    locate_competition_dir,
    locate_external_chips,
    read_csv,
    split_rows,
)
from roads.inference import tta_prob
from roads.model import build_model, seg_loss
from roads.vectorize import ThresholdSweep


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir", type=Path, help="folder holding Train.csv and SampleSubmission.csv"
    )
    parser.add_argument("--external-dir", type=Path, help="folder holding the SpaceNet 3 chips")
    parser.add_argument(
        "--no-external", action="store_true", help="train without the SpaceNet 3 chips"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("runs/seed42"), help="checkpoints and metrics"
    )
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--size", type=int, default=TrainConfig.size)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--encoder", default=TrainConfig.encoder)
    parser.add_argument("--encoder-weights", default="imagenet", choices=("imagenet", "none"),
                        help="'none' trains from scratch, for offline or CPU smoke runs")
    parser.add_argument("--val-fraction", type=float, default=TrainConfig.val_fraction)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument(
        "--time-guard",
        type=int,
        default=TrainConfig.time_guard_seconds,
        help="stop training after this many seconds (Kaggle kernels are time limited)",
    )
    parser.add_argument("--limit-train", type=int, default=0,
                        help="use only the first N training tiles, for smoke runs")
    parser.set_defaults(func=run)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        seed=args.seed,
        size=args.size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        encoder=args.encoder,
        encoder_weights=None if args.encoder_weights == "none" else args.encoder_weights,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
        time_guard_seconds=args.time_guard,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)

    data_dir = Path(args.data_dir) if args.data_dir else locate_competition_dir()
    labeled = read_csv(data_dir / "Train.csv")
    sample = read_csv(data_dir / "SampleSubmission.csv")
    train_rows, val_rows = split_rows(labeled, cfg.val_fraction, cfg.val_split_seed)
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    print(f"{len(train_rows)} train {len(val_rows)} val {len(sample)} test", flush=True)

    datasets = [RoadTiles(train_rows, data_dir, cfg.size, labeled=True, aug=True,
                          line_width=cfg.line_width_px)]
    external_files: list[Path] = []
    if not args.no_external:
        chips = {"root": args.external_dir} if args.external_dir else {}
        _, external_files = locate_external_chips(**chips)
        datasets.append(ExtTiles(external_files * cfg.external_repeat, aug=True))
        print(f"external chips {len(external_files)}", flush=True)
    train_ds = torch.utils.data.ConcatDataset(datasets)

    model = build_model(cfg.encoder, cfg.encoder_weights, device=device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * (len(train_ds) // cfg.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=cfg.lr, total_steps=steps, pct_start=0.15
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        RoadTiles(val_rows, data_dir, cfg.size, labeled=True, line_width=cfg.line_width_px),
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
    )

    @torch.inference_mode()
    def holdout_loss() -> float:
        model.eval()
        total = 0.0
        for x, y in val_loader:
            total += seg_loss(model(x.to(device)), y.to(device)).item() * len(x)
        return total / len(val_rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    best_loss, history = float("inf"), []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, epoch_start = 0.0, time.time()
        for x, y in train_loader:
            optimiser.zero_grad(set_to_none=True)
            loss = seg_loss(model(x.to(device)), y.to(device))
            loss.backward()
            optimiser.step()
            scheduler.step()
            running += loss.item() * len(x)
        if time.time() - started > cfg.time_guard_seconds:
            print("time guard hit; stopping training", flush=True)
            break
        val_loss = holdout_loss()
        record = {
            "epoch": epoch,
            "train_loss": round(running / (len(train_loader) * cfg.batch_size), 4),
            "val_loss": round(val_loss, 4),
            "sec": round(time.time() - epoch_start, 1),
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        torch.save(model.state_dict(), out_dir / "last.pt")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), out_dir / "best.pt")
    print(f"best val loss {best_loss:.4f} after {time.time() - started:.0f}s", flush=True)

    chosen, chosen_f1, scores, threshold = pick_checkpoint(
        model, out_dir, val_loader, device, cfg.vectorize.thresholds
    )
    model.load_state_dict(torch.load(out_dir / chosen))
    model.eval()
    print(f"chosen {chosen} mask F1 {chosen_f1:.4f} at threshold {threshold}", flush=True)

    metrics = {
        "history": history,
        "threshold": threshold,
        "seed": cfg.seed,
        "checkpoint": chosen,
        "val_mask_f1": {str(k): round(v, 4) for k, v in scores.items()},
        "size": cfg.size,
        "epochs": cfg.epochs,
        "train_items": len(train_ds),
        "external_chips": len(external_files),
        "external_repeat": cfg.external_repeat,
        "encoder": cfg.encoder,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'metrics.json'}", flush=True)
    return 0


def pick_checkpoint(
    model: torch.nn.Module,
    out_dir: Path,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    thresholds,
) -> tuple[str, float, dict[float, float], float]:
    """Score every saved checkpoint on the holdout and return the best one."""
    chosen, best_f1, best_scores = "last.pt", -1.0, {t: 0.0 for t in thresholds}
    for name in ("best.pt", "last.pt"):
        path = out_dir / name
        if not path.exists():
            continue
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        sweep = ThresholdSweep(thresholds)
        with torch.inference_mode():
            for x, y in val_loader:
                prob = tta_prob(model, x, device)[:, 0].numpy()
                sweep.update(prob, y[:, 0].numpy())
        scores = sweep.scores()
        best = max(scores.values())
        print(f"checkpoint {name} best F1 {best:.4f}", flush=True)
        if best > best_f1:
            chosen, best_f1, best_scores = name, best, scores
    threshold = max(best_scores, key=best_scores.get)
    return chosen, best_f1, best_scores, threshold
