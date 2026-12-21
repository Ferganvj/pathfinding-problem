"""Per-cell filtering over time: block quickly, free slowly, and know when not to know.

Each frame gives every cell one observation: occupied, clear, moving or ambiguous.
- Moving (something is changing in the cell, like a hand): UNKNOWN at once, and
  for `unknown_hold` frames after the motion stops.
- Occupied for `block_frames` frames in a row: BLOCKED.
- Clear for `free_frames` frames in a row: FREE.
- Ambiguous: no change of state, and both counts restart.
Every cell starts UNKNOWN, so nothing is trusted before it has been seen.

Asymmetric on purpose: a missed obstacle can cause a collision, a false one only
a detour, so blocking takes 2 frames and freeing takes 10 (about 70 ms and 330 ms
at 30 fps).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from world import BLOCKED, FREE, UNKNOWN

CLEAR, OCCUPIED, MOVING, AMBIGUOUS = 0, 1, 2, 3


@dataclass
class FilterParams:
    block_frames: int = 2
    free_frames: int = 10
    unknown_hold: int = 3


class CellFilter:
    def __init__(self, rows: int, cols: int, params: FilterParams = FilterParams()):
        self.p = params
        self.state = np.full((rows, cols), UNKNOWN, np.uint8)
        self.occ = np.zeros((rows, cols), np.int32)
        self.clear = np.zeros((rows, cols), np.int32)
        self.hold = np.zeros((rows, cols), np.int32)

    def update(self, obs: np.ndarray) -> np.ndarray:
        """`obs`: per-cell CLEAR / OCCUPIED / MOVING / AMBIGUOUS. Returns the filtered states."""
        p = self.p
        moving = obs == MOVING
        self.occ = np.where(obs == OCCUPIED, self.occ + 1, 0)
        self.clear = np.where(obs == CLEAR, self.clear + 1, 0)
        self.hold = np.where(moving, p.unknown_hold, np.maximum(self.hold - 1, 0))
        st = self.state
        st = np.where(self.occ >= p.block_frames, BLOCKED, st)
        st = np.where(self.clear >= p.free_frames, FREE, st)
        st = np.where(moving | (self.hold > 0), UNKNOWN, st)
        self.state = st.astype(np.uint8)
        return self.state.copy()

    def reset(self) -> None:
        self.state[:] = UNKNOWN
        self.occ[:] = 0
        self.clear[:] = 0
        self.hold[:] = 0


def inflation_cells(cell_mm: float, robot_radius_mm: float, latency_s: float, speed_mm_s: float) -> int:
    """How many cells to grow obstacles by (PLAN.md, timing budget).

    A robot drives cell centre to cell centre, so it keeps half a cell of clearance
    from a blocked neighbour. Anything beyond that (its radius plus the distance it
    covers during the system's latency) is added in whole cells.
    """
    need = robot_radius_mm + latency_s * speed_mm_s - cell_mm / 2
    return max(0, int(np.ceil(need / cell_mm)))


def inflate(states: np.ndarray, cells: int) -> np.ndarray:
    """Grow BLOCKED and UNKNOWN cells by `cells` (8-connected). UNKNOWN wins over BLOCKED where both grow."""
    if cells <= 0:
        return states.copy()
    out = states.copy()
    rows, cols = states.shape
    for state in (BLOCKED, UNKNOWN):
        src = states == state
        grown = np.zeros_like(src)
        for dy in range(-cells, cells + 1):
            for dx in range(-cells, cells + 1):
                ys = slice(max(dy, 0), rows + min(dy, 0))
                yd = slice(max(-dy, 0), rows + min(-dy, 0))
                xs = slice(max(dx, 0), cols + min(dx, 0))
                xd = slice(max(-dx, 0), cols + min(-dx, 0))
                grown[yd, xd] |= src[ys, xs]
        out[grown & ((out == FREE) | (state == UNKNOWN))] = state
    return out
