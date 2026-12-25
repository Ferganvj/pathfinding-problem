"""What the model sees of each tile (10 × 10 mm of table top).

All features compare the current top-down view with the reference photo of the
empty table, after the pipeline has evened out the light. They are chosen for the
question the classical comparison can't answer: is this darker patch a shadow or
an object? A shadow only scales the brightness, so the table's own pattern (its
printed grid, its grain) stays visible, and the colour hardly changes. An object
covers the pattern.

The last two say how unlike *this* empty table a tile looks (learn/anomaly.py, learned
when the reference photo is taken). Tables differ in grain and print; this is how the
model knows what is ordinary on the one in front of it.
"""
from __future__ import annotations

import cv2
import numpy as np

TILES_PER_CELL = 5
NAMES = ["light", "light3", "light7", "colour_a", "colour_b", "colour", "colour3", "rough", "pattern_slope",
         "pattern_match", "pattern_left", "pattern_ref", "edges", "edges3", "gain"] + \
        [f"{what}_{d}" for d in ("l", "r", "u", "d") for what in ("light", "colour")] + \
        [f"light_far_{d}" for d in ("l", "r", "u", "d")] + ["odd", "odd3"]
N_FEATURES = len(NAMES)


def _tiles(img: np.ndarray, shape) -> np.ndarray:
    return cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def _wide(a: np.ndarray, n: int) -> np.ndarray:
    return cv2.blur(a, (n, n), borderType=cv2.BORDER_REPLICATE)


def _shift(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    p = np.pad(a, max(abs(dx), abs(dy)), mode="edge")
    m = max(abs(dx), abs(dy))
    return p[m + dy:m + dy + a.shape[0], m + dx:m + dx + a.shape[1]]


def _pattern(gray: np.ndarray) -> np.ndarray:
    return gray - cv2.blur(gray, (15, 15), borderType=cv2.BORDER_REPLICATE)


def tile_features(lab: np.ndarray, ref_lab: np.ndarray, gray: np.ndarray, ref_gray: np.ndarray, gain,
                  rows: int, cols: int) -> np.ndarray:
    """(rows·5, cols·5, N_FEATURES - 2) float32; `with_oddness` adds the rest.

    `lab`, `ref_lab`: top-down Lab images, lightness already divided by `gain`;
    `gray`, `ref_gray`: the same views in grey, before that division.
    """
    shape = (rows * TILES_PER_CELL, cols * TILES_PER_CELL)
    ratio = np.log(np.maximum(lab[..., 0], 4.0) / np.maximum(ref_lab[..., 0], 4.0)).astype(np.float32)
    light = _tiles(ratio, shape)
    rough = np.sqrt(np.maximum(_tiles(ratio * ratio, shape) - light * light, 0))
    da = _tiles((lab[..., 1] - ref_lab[..., 1]).astype(np.float32), shape) / 10
    db = _tiles((lab[..., 2] - ref_lab[..., 2]).astype(np.float32), shape) / 10
    colour = np.hypot(da, db)
    g = np.broadcast_to(np.asarray(gain, np.float32), gray.shape)
    cur, ref = _pattern(gray.astype(np.float32) / g), _pattern(ref_gray.astype(np.float32))
    xy, xx, yy = (_wide(_tiles(a, shape), 3) for a in (cur * ref, ref * ref, cur * cur))
    slope = xy / (xx + 1.0)                                  # 1: the pattern is as in the photo; 0: covered
    match = xy / np.sqrt((xx + 0.5) * (yy + 0.5))
    left = np.log((yy + 1.0) / (xx + 1.0))                   # more, or less, pattern than there should be
    e = np.abs(cv2.Sobel(cur, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(cur, cv2.CV_32F, 0, 1)) \
        - np.abs(cv2.Sobel(ref, cv2.CV_32F, 1, 0)) - np.abs(cv2.Sobel(ref, cv2.CV_32F, 0, 1))
    edges = _tiles(np.clip(e, 0, 200), shape) / 20
    out = [light, _wide(light, 3), _wide(light, 7), da, db, colour, _wide(colour, 3), rough * 5, slope, match, left,
           np.log(xx + 1.0), edges, _wide(edges, 3), _tiles(g.astype(np.float32), shape) - 1]
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        out += [_shift(light, dx, dy), _shift(colour, dx, dy)]
    for dx, dy in ((-5, 0), (5, 0), (0, -5), (0, 5)):
        out.append(_shift(light, dx, dy))
    return np.clip(np.stack(out, -1), -8, 8).astype(np.float32)


def with_oddness(features: np.ndarray, odd: np.ndarray) -> np.ndarray:
    """Add the empty-table score of every tile to the features `tile_features` made."""
    odd = np.log1p(np.minimum(odd, 50)).astype(np.float32)
    return np.concatenate([features, odd[..., None], _wide(odd, 3)[..., None]], -1)


def to_cells(tiles: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """(rows, cols, 25, …) from a (rows·5, cols·5, …) tile map."""
    k = TILES_PER_CELL
    t = tiles.reshape(rows, k, cols, k, *tiles.shape[2:])
    return np.moveaxis(t, 1, 2).reshape(rows, cols, k * k, *tiles.shape[2:])
