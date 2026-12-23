"""What a map source reports about the world, one snapshot at a time.

A snapshot is a full picture, never a diff: the grid of cell states, where the
robots are, and whether the source can be trusted at all. The engine side works
out what changed (see world/sync.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

FREE, BLOCKED, UNKNOWN = 0, 1, 2
STATE_NAMES = {FREE: "free", BLOCKED: "blocked", UNKNOWN: "unknown"}

Cell = Tuple[int, int]                      # (x, y) = (column, row), as in the planner


@dataclass
class RobotSeen:
    cell: Cell
    xy_mm: Tuple[float, float]              # centre on the table, parallax-corrected


@dataclass
class Snapshot:
    t: float                                 # capture time of the frame, seconds
    frame: int
    states: np.ndarray                       # (rows, cols) uint8: FREE / BLOCKED / UNKNOWN
    robots: Dict[int, RobotSeen] = field(default_factory=dict)
    lost_robots: List[int] = field(default_factory=list)   # seen before, hidden now
    healthy: bool = True                     # False: the table pose is lost; every cell is UNKNOWN
    note: str = ""                           # why the snapshot is unhealthy, or other news
    # Cells where this very frame shows something (robots excluded), before any filtering
    # over time. Too jumpy to act on; used to follow moving things (world/sync.py).
    seen_now: Optional[np.ndarray] = None    # (rows, cols) bool
    timings: Dict[str, float] = field(default_factory=dict)  # seconds per pipeline stage

    @property
    def rows(self) -> int:
        return int(self.states.shape[0])

    @property
    def cols(self) -> int:
        return int(self.states.shape[1])

    def cells(self, state: int) -> List[Cell]:
        ys, xs = np.nonzero(self.states == state)
        return [(int(x), int(y)) for x, y in zip(xs, ys)]
