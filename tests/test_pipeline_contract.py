"""The packaged pipeline must produce exactly what the submitted script produced.

``tests/golden/vectorize_golden.json`` is generated from the original
competition script by ``tools/generate_golden.py``. If this test fails, the
vectoriser has drifted away from the code that scored on the leaderboard, and
that is a decision to make on purpose, not by accident.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from shapely import to_wkt

from roads.config import VectorizeConfig
from roads.vectorize import predict_geometry
from synthetic import CASES

GOLDEN = Path(__file__).parent / "golden" / "vectorize_golden.json"


@pytest.mark.parametrize("name", sorted(CASES))
def test_vectoriser_matches_the_original_script(name):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    prob, width, height, threshold = CASES[name]()
    cfg = VectorizeConfig()
    geometry = predict_geometry(
        prob,
        width,
        height,
        threshold,
        min_component_px=cfg.min_component_px,
        max_vertices=cfg.max_vertices,
        simplify_tolerance=cfg.simplify_tolerance,
    )
    assert to_wkt(geometry, rounding_precision=cfg.rounding_precision) == golden[name]
