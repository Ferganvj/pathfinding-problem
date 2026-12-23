"""What this table normally looks like, learned from the empty table alone.

The idea of PatchCore (Roth et al., CVPR 2022): remember what normal patches look
like and measure how far a new patch is from the nearest one. No labels, no
training on objects. PatchCore takes its patches from a large pretrained network;
this version uses the tile features that don't depend on brightness (colour, and
whether the table's pattern is still there), so it fits in memory, needs no
download and learns the table in about a second when the reference photo is taken.

A shadow is part of what an empty table can look like, but the reference photo has
none, so the table is also shown to it under made-up soft-edged shadows.

It has one job: a veto. The learned model may not clear a cell that looks unlike
anything the empty table has shown.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .features import NAMES

COLUMNS = [NAMES.index(n) for n in ("colour_a", "colour_b", "colour3", "pattern_slope", "pattern_match", "pattern_left")]


def cast_shadows(topdown: np.ndarray, rng, light: float = 1.0) -> np.ndarray:
    """The same photo with a few soft-edged darker patches, and overall brightness `light`."""
    h, w = topdown.shape[:2]
    shade = np.full((h, w), light, np.float32)
    for _ in range(int(rng.integers(3, 8))):
        centre, size = rng.uniform([0, 0], [w, h]), rng.uniform(25, 130)
        pts = centre + rng.normal(0, 0.5, (6, 2)) * size
        mask = np.zeros((h, w), np.float32)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pts).astype(np.int32)), 1.0)
        mask = cv2.GaussianBlur(mask, (0, 0), float(rng.uniform(2, 5)))
        shade *= 1 - float(rng.uniform(0.15, 0.6)) * mask
    return np.clip(np.rint(topdown * shade[..., None]), 0, 255).astype(np.uint8)


class EmptyTable:
    def __init__(self, bank: np.ndarray, scale: np.ndarray, limit: float):
        self.bank, self.scale, self.limit = bank, scale, limit

    @classmethod
    def fit(cls, features: np.ndarray, size: int = 400, quantile: float = 0.999, slack: float = 1.2,
            seed: int = 0) -> "EmptyTable":
        """`features`: tile features of several frames of the empty table, any light."""
        x = features.reshape(-1, features.shape[-1])[:, COLUMNS]
        rng = np.random.default_rng(seed)
        x = x[rng.permutation(len(x))]
        scale = np.maximum(x.std(0), [0.05, 0.05, 0.05, 0.1, 0.1, 0.1]).astype(np.float32)
        x = (x / scale).astype(np.float32)
        fit, held = x[:min(len(x) // 2, 12000)], x[len(x) // 2:][:6000]
        # greedy farthest-point selection: a small set that still covers all of `fit`
        idx = [0]
        d = ((fit - fit[0]) ** 2).sum(1)
        for _ in range(min(size, len(fit)) - 1):
            idx.append(int(np.argmax(d)))
            d = np.minimum(d, ((fit - fit[idx[-1]]) ** 2).sum(1))
        model = cls(fit[idx], scale, 1.0)
        model.limit = float(np.quantile(model._distance(held), quantile)) * slack + 1e-6
        return model

    def _distance(self, x: np.ndarray) -> np.ndarray:
        d = (x * x).sum(1)[:, None] + (self.bank * self.bank).sum(1)[None] - 2 * x @ self.bank.T
        return np.sqrt(np.maximum(d.min(1), 0))

    def score(self, features: np.ndarray) -> np.ndarray:
        """Per tile; above 1 means unlike anything seen on the empty table."""
        x = (features.reshape(-1, features.shape[-1])[:, COLUMNS] / self.scale).astype(np.float32)
        return (self._distance(x) / self.limit).reshape(features.shape[:-1])
