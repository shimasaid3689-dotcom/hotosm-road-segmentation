"""Deterministic probability maps shared by the vectoriser tests and the golden file."""

from __future__ import annotations

import numpy as np


def parallel_lines():
    """Two thick bars, one faint, plus a 4 px blob that is below the size cut."""
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[12:18, 4:60] = 0.92
    prob[40:45, 4:60] = 0.77
    prob[30:32, 30:32] = 0.95
    return prob, 128, 128, 0.45


def diagonal_and_ring():
    """A diagonal bar and a ring, which exercises loops in the tracer."""
    prob = np.zeros((96, 96), dtype=np.float32)
    for i in range(10, 86):
        prob[i - 2 : i + 2, i - 2 : i + 2] = 0.88
    rows, cols = np.ogrid[:96, :96]
    ring = (rows - 60) ** 2 + (cols - 30) ** 2
    prob[(ring >= 18**2) & (ring <= 22**2)] = 0.6
    return prob, 96, 96, 0.5


def below_threshold():
    """Every pixel is under the threshold, so the geometry must come back empty."""
    return np.full((48, 48), 0.3, dtype=np.float32), 200, 160, 0.6


CASES = {
    "parallel_lines": parallel_lines,
    "diagonal_and_ring": diagonal_and_ring,
    "below_threshold": below_threshold,
}
