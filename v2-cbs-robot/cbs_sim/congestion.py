"""Predictive congestion field — drifting Gaussian hotspots with horizon prediction."""
from __future__ import annotations
import math
from typing import List
from .types import Cell
from .grid import mulberry32


class CongestionField:
    def __init__(self, rows: int, cols: int, horizon: int):
        self.rows = rows
        self.cols = cols
        self.horizon = horizon
        self.tick = 0
        self.base: List[float] = [0.0] * (rows * cols)
        self.predicted: List[List[float]] = [[0.0] * (rows * cols) for _ in range(horizon)]
        self.hotspots: List[dict] = []


def make_congestion(rows: int, cols: int, horizon: int, seed: int = 7) -> CongestionField:
    rng = mulberry32(seed)
    field = CongestionField(rows, cols, horizon)
    hotspot_count = max(2, round(rows * cols / 60))
    for _ in range(hotspot_count):
        field.hotspots.append({
            "x": rng() * cols,
            "y": rng() * rows,
            "phase": rng() * math.pi * 2,
            "speed": 0.04 + rng() * 0.08,
            "radius": 2 + rng() * 4,
        })
    recompute(field, 0)
    return field


def intensity_at(field: CongestionField, x: float, y: float, t: int) -> float:
    v = 0.0
    for h in field.hotspots:
        cx = h["x"] + math.cos(h["phase"] + t * h["speed"]) * 1.5
        cy = h["y"] + math.sin(h["phase"] + t * h["speed"]) * 1.5
        dx = x - cx
        dy = y - cy
        d2 = dx * dx + dy * dy
        v += math.exp(-d2 / (2 * h["radius"] * h["radius"]))
    return min(1.0, v / (len(field.hotspots) * 0.6))


def recompute(field: CongestionField, tick: int) -> None:
    field.tick = tick
    for y in range(field.rows):
        for x in range(field.cols):
            field.base[y * field.cols + x] = intensity_at(field, x, y, tick)
    for h in range(field.horizon):
        for y in range(field.rows):
            for x in range(field.cols):
                field.predicted[h][y * field.cols + x] = intensity_at(field, x, y, tick + h)


def congestion_at(field: CongestionField, c: Cell, t: int) -> float:
    if c.x < 0 or c.y < 0 or c.x >= field.cols or c.y >= field.rows:
        return 0.0
    if t <= 0:
        return field.base[c.y * field.cols + c.x]
    h = min(field.horizon - 1, max(0, t))
    return field.predicted[h][c.y * field.cols + c.x]


def run_predictive_model(field: CongestionField, tick: int) -> None:
    recompute(field, tick)
