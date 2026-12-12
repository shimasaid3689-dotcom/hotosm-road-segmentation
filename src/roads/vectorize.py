"""Turn a probability map into WKT centre lines.

The steps are: resize the probability map back to the native tile size,
threshold it, thin the mask to a one-pixel skeleton (Zhang-Suen), drop
connected components shorter than ``min_component_px``, trace the skeleton
into polylines, simplify, and cap the total vertex count per tile.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from PIL import Image
from scipy.ndimage import label
from shapely.geometry import LineString, MultiLineString


def thin_mask(binary: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning, in place on an internal copy.

    Returns a uint8 array of 0/255. The two sub-iterations remove north-west and
    south-east boundary pixels alternately until nothing changes, which is what
    makes the skeleton one pixel wide.
    """
    mask = (np.asarray(binary) > 0).astype(np.uint8)
    center = mask[1:-1, 1:-1]
    neighbours = (
        mask[:-2, 1:-1],
        mask[:-2, 2:],
        mask[1:-1, 2:],
        mask[2:, 2:],
        mask[2:, 1:-1],
        mask[2:, :-2],
        mask[1:-1, :-2],
        mask[:-2, :-2],
    )
    n_, _, e_, _, s_, _, w_, _ = neighbours
    while True:
        changed = False
        for a, b, c, d in ((n_, e_, s_, w_), (e_, n_, w_, s_)):
            count = sum(neighbours)
            transitions = sum(
                (n == 0).astype(np.uint8) & f
                for n, f in zip(neighbours, neighbours[1:] + neighbours[:1], strict=True)
            )
            delete = (
                (center != 0)
                & (count >= 2)
                & (count <= 6)
                & (transitions == 1)
                & (a * b * c == 0)
                & (b * c * d == 0)
            )
            changed |= bool(delete.any())
            center[delete] = 0
        if not changed:
            return mask * 255


def trace_paths(skeleton: np.ndarray) -> Iterator[list[tuple[int, int]]]:
    """Walk a one-pixel skeleton into polylines of ``(row, col)`` pixels.

    Endpoints and junctions are visited first, then remaining loops, and an
    edge is only consumed once, so the output partitions the skeleton.
    """
    pixels = {tuple(pixel) for pixel in np.argwhere(skeleton)}
    graph: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for row, col in sorted(pixels):
        adjacent = []
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            other = row + dy, col + dx
            if other in pixels and not (
                dy and dx and ((row + dy, col) in pixels or (row, col + dx) in pixels)
            ):
                adjacent.append(other)
        graph[row, col] = adjacent
    used: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for node in sorted(graph, key=lambda it: (len(graph[it]) == 2, it)):
        for neighbour in graph[node]:
            edge = tuple(sorted((node, neighbour)))
            if edge in used:
                continue
            path = [node, neighbour]
            used.add(edge)
            while len(graph[path[-1]]) == 2:
                a, b = graph[path[-1]]
                follow = b if a == path[-2] else a
                edge = tuple(sorted((path[-1], follow)))
                if edge in used:
                    break
                used.add(edge)
                path.append(follow)
            yield path


def predict_geometry(
    prob: np.ndarray,
    width: int,
    height: int,
    threshold: float,
    min_component_px: int = 12,
    max_vertices: int = 4096,
    simplify_tolerance: float = 0.6,
) -> MultiLineString:
    """Vectorise one probability map into a ``MultiLineString``.

    Coordinates come back in the tile's native pixel space with a half-pixel
    offset, which is what the leaderboard's centreline metrics expect.
    """
    resized = np.asarray(Image.fromarray(prob).resize((width, height), Image.Resampling.BILINEAR))
    skeleton = thin_mask(np.pad(resized >= threshold, 1))[1:-1, 1:-1] > 0
    components, _ = label(skeleton, structure=np.ones((3, 3), dtype=bool))
    keep = np.bincount(components.ravel()) >= min_component_px
    keep[0] = False
    lines = []
    for trace in trace_paths(keep[components]):
        coordinates = [(col + 0.5, row + 0.5) for row, col in trace]
        line = LineString(coordinates).simplify(simplify_tolerance)
        if line.length > 0:
            lines.append(line)
    if sum(len(line.coords) for line in lines) > max_vertices:
        kept, remaining = [], max_vertices
        for line in sorted(lines, key=lambda item: item.length, reverse=True):
            vertices = len(line.coords)
            if vertices <= remaining:
                kept.append(line)
                remaining -= vertices
        lines = kept
    return MultiLineString(lines)


class ThresholdSweep:
    """Accumulate a micro-averaged mask F1 for several thresholds in one pass.

    The score for a threshold is ``2 * matched / (predicted + labelled)`` over
    every tile seen so far, not the mean of per-tile scores, so large tiles
    count for more, as they do on the leaderboard.
    """

    def __init__(self, thresholds: Sequence[float]) -> None:
        self.thresholds = tuple(thresholds)
        self.matched = dict.fromkeys(self.thresholds, 0)
        self.predicted = dict.fromkeys(self.thresholds, 0)
        self.labelled = 0

    def update(self, prob: np.ndarray, truth: np.ndarray) -> None:
        truth_mask = np.asarray(truth) > 0
        self.labelled += int(truth_mask.sum())
        for threshold in self.thresholds:
            guess = np.asarray(prob) >= threshold
            self.matched[threshold] += int((guess & truth_mask).sum())
            self.predicted[threshold] += int(guess.sum())

    def scores(self) -> dict[float, float]:
        return {
            threshold: 2 * self.matched[threshold] / (self.predicted[threshold] + self.labelled)
            for threshold in self.thresholds
        }
