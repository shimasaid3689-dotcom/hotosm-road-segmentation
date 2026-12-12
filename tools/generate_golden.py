"""Regenerate ``tests/golden/vectorize_golden.json`` from the original competition script.

The two ``train_unet_r101_*.py`` scripts are the exact code that produced the
submitted scores, so the refactored package is checked against them instead of
against itself. Run this only when you deliberately change the vectoriser:

    python tools/generate_golden.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label
from shapely import to_wkt
from shapely.geometry import LineString, MultiLineString

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "train_unet_r101_seed42.py"
GOLDEN = ROOT / "tests" / "golden" / "vectorize_golden.json"


def load_cases():
    spec = importlib.util.spec_from_file_location("synthetic", ROOT / "tests" / "synthetic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CASES


def load_legacy_vectoriser(threshold: float) -> dict:
    """Execute the vectoriser half of the original script in a scratch namespace."""
    source = LEGACY.read_text(encoding="utf-8")
    block = source[source.index("def thin_mask(") : source.index("test_loader =")]
    namespace = {
        "np": np,
        "Image": Image,
        "label": label,
        "LineString": LineString,
        "MultiLineString": MultiLineString,
        "thr": threshold,
    }
    exec(compile(block, str(LEGACY), "exec"), namespace)
    return namespace


def main() -> int:
    golden = {}
    for name, case in load_cases().items():
        prob, width, height, threshold = case()
        legacy = load_legacy_vectoriser(threshold)
        geometry = legacy["predict_geometry"](prob, width, height)
        golden[name] = to_wkt(geometry, rounding_precision=3)
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {GOLDEN} ({len(golden)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
