"""CSV helpers, WKT rasterisation and the two datasets used for training."""

from __future__ import annotations

import csv
import random
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from shapely import from_wkt, get_parts

#: Where the competition data sits when the scripts run as a Kaggle kernel.
KAGGLE_DATA_ROOTS: tuple[Path, ...] = (
    Path("/kaggle/input/hotosm-data"),
    Path("/kaggle/input/datasets/mohameds727/hotosm-data"),
)
KAGGLE_INPUT = Path("/kaggle/input")


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a competition CSV, tolerating the BOM Zindi ships in its exports."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def split_rows(
    rows: Sequence[dict[str, str]],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Hold out a fixed slice of the labelled tiles.

    The shuffle uses its own :class:`random.Random` seeded with ``seed``, so the
    split is identical on every run and does not depend on the caller having
    seeded the global RNG.
    """
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_fraction))
    val_ids = {row["ID"] for row in shuffled[:n_val]}
    train = [row for row in rows if row["ID"] not in val_ids]
    val = [row for row in rows if row["ID"] in val_ids]
    return train, val


def rasterize_wkt(wkt: str, width: int, height: int, line_width: int = 5) -> Image.Image:
    """Draw a WKT line geometry onto a single-channel mask at native tile size.

    A 5 px pen is deliberate: the target is the road centreline, and a wider
    pen gives the loss something to learn from at 512 px where a 1 px line
    would be a handful of positives per tile.
    """
    mask = Image.new("L", (width, height))
    draw = ImageDraw.Draw(mask)
    for line in get_parts(from_wkt(wkt)):
        if line.geom_type == "LineString" and line.length > 0:
            draw.line(list(line.coords), fill=1, width=line_width)
    return mask


def mask_to_tensor(mask: Image.Image, size: int) -> torch.Tensor:
    """Resize a mask to the training size without inventing intermediate values."""
    array = np.array(mask.resize((size, size), Image.Resampling.NEAREST))
    return torch.from_numpy(array).float().unsqueeze(0)


def load_tile(path: str | Path, size: int) -> tuple[torch.Tensor, int, int]:
    """Load one tile as a CHW float tensor in [0, 1], plus its native size."""
    with Image.open(path) as source:
        width, height = source.size
        image = source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    return tensor, width, height


def augment_pair(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """90-degree rotations, a horizontal flip and a brightness/contrast jitter.

    Image and mask always get the same geometric transform. The jitter is
    applied to the image only, which is what the competition runs did.
    """
    k = random.randint(0, 3)
    x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (1, 2))
    if random.random() < 0.5:
        x, y = x.flip(2), y.flip(2)
    x = (x * (0.8 + 0.4 * random.random()) + 0.1 * (random.random() - 0.5)).clamp(0, 1)
    return x, y


class RoadTiles(torch.utils.data.Dataset):
    """Labelled or unlabelled competition tiles from ``<root>/images``."""

    def __init__(
        self,
        rows: Sequence[dict[str, str]],
        root: str | Path,
        size: int = 512,
        labeled: bool = False,
        aug: bool = False,
        line_width: int = 5,
    ) -> None:
        self.rows = list(rows)
        self.root = Path(root)
        self.size = size
        self.labeled = labeled
        self.aug = aug
        self.line_width = line_width

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        tile_id = row["ID"]
        x, width, height = load_tile(self.root / "images" / f"{tile_id}.png", self.size)
        if not self.labeled:
            return x, tile_id, width, height
        mask = rasterize_wkt(row["geometry"], width, height, self.line_width)
        y = mask_to_tensor(mask, self.size)
        if self.aug:
            x, y = augment_pair(x, y)
        return x, y


class ExtTiles(torch.utils.data.Dataset):
    """Extra chips (SpaceNet 3 Khartoum) with ``images/`` and ``masks/`` folders."""

    def __init__(self, files: Iterable[str | Path], aug: bool = False) -> None:
        self.files = [Path(f) for f in files]
        self.aug = aug

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]
        with Image.open(path) as source:
            x = torch.from_numpy(np.array(source.convert("RGB"))).permute(2, 0, 1).float() / 255
        mask_path = Path(str(path).replace("/images/", "/masks/"))
        with Image.open(mask_path) as source:
            y = torch.from_numpy((np.array(source) > 127).astype(np.float32)).unsqueeze(0)
        if self.aug:
            x, y = augment_pair(x, y)
        return x, y


def locate_competition_dir(
    roots: Sequence[str | Path] = KAGGLE_DATA_ROOTS,
    extract_to: str | Path = "/tmp/data",
) -> Path:
    """Find ``Train.csv`` in the attached Kaggle datasets, unzipping if needed."""
    extract_to = Path(extract_to)
    for root in roots:
        root = Path(root)
        if (root / "zindi" / "Train.csv").exists():
            return root / "zindi"
        archives = sorted(root.rglob("hotosm_zindi.zip")) if root.exists() else []
        if archives:
            extract_to.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archives[0]) as archive:
                archive.extractall(extract_to)
            return extract_to / "zindi"
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for train_csv in root.rglob("Train.csv"):
            return train_csv.parent
    raise FileNotFoundError(
        "no Train.csv found; pass --data-dir or attach the hotosm-data dataset"
    )


def locate_external_chips(
    root: str | Path = KAGGLE_INPUT,
    extract_to: str | Path = "/tmp/sn3",
) -> tuple[Path, list[Path]]:
    """Find the SpaceNet 3 chips, returning their root and sorted image paths."""
    root = Path(root)
    extract_to = Path(extract_to)
    archives = sorted(root.rglob("sn3_khartoum.zip")) if root.exists() else []
    if archives:
        with zipfile.ZipFile(archives[0]) as archive:
            archive.extractall(extract_to)
        chips_root = extract_to / "sn3"
    else:
        candidates = [
            path.parent
            for path in root.rglob("images")
            if path.is_dir() and path.parent.name == "sn3"
        ]
        if not candidates:
            raise FileNotFoundError("no SpaceNet 3 chips found; pass --external-dir")
        chips_root = candidates[0]
    files = sorted((chips_root / "images").glob("*.png"))
    return chips_root, files
