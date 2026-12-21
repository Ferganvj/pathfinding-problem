"""Apply perception snapshots to the replanning engine.

- BLOCKED cells become walls (only walls this sync added are ever removed again,
  so walls from a loaded map stay put).
- UNKNOWN cells (a hand, a hidden robot) become temporary obstacles: robots avoid
  them while they last, as they do the walking person in the simulator.
- Real robots the camera sees, but the engine doesn't plan for, are obstacles too
  (`robots_as_obstacles`; in M5 the engine's robots are virtual).
- A robot whose own cell, or the cell it is moving into, turns BLOCKED or UNKNOWN
  is stopped: it doesn't start another move while that lasts.
- An unhealthy snapshot, or none for `stale_s` seconds, stops every robot. The map
  is left as it was: nothing new can be trusted, and robots aren't moving anyway.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from . import BLOCKED, UNKNOWN, Snapshot

Cell = Tuple[int, int]


@dataclass
class SyncReport:
    added: List[Cell] = field(default_factory=list)
    removed: List[Cell] = field(default_factory=list)
    unknown: int = 0
    stopped: List[str] = field(default_factory=list)
    note: str = ""


class MapSync:
    def __init__(self, engine, stale_s: float = 0.5, robots_as_obstacles: bool = True):
        self.engine = engine
        self.stale_s = stale_s
        self.robots_as_obstacles = robots_as_obstacles
        self.camera_walls: Set[Cell] = set()
        self.last_healthy_t: Optional[float] = None
        self.stops = 0

    def _stop(self, robots) -> List[str]:
        out = []
        for r in robots:
            if self.engine.stall.get(r, 0) <= 0:        # one tick at a time, so stops don't pile up
                self.engine.delay(r, 1)
            out.append(r)
        if out:
            self.stops += 1
        return out

    def apply(self, snap: Snapshot) -> SyncReport:
        eng = self.engine
        if (snap.rows, snap.cols) != (eng.rows, eng.cols):
            raise ValueError(f"snapshot grid {snap.cols}×{snap.rows} doesn't match the engine's {eng.cols}×{eng.rows}")
        if not snap.healthy:
            return SyncReport(stopped=self._stop(sorted(eng.pos)), note=snap.note or "camera unhealthy")
        self.last_healthy_t = snap.t
        blocked = set(snap.cells(BLOCKED))
        unknown = set(snap.cells(UNKNOWN))
        if self.robots_as_obstacles:
            blocked |= {r.cell for r in snap.robots.values()}
        rep = SyncReport(unknown=len(unknown))
        rep.removed = eng.remove_walls(sorted(self.camera_walls - blocked))
        self.camera_walls -= set(rep.removed)
        rep.added = eng.add_walls(sorted(blocked - eng.walls))
        self.camera_walls |= set(rep.added)
        eng.set_obstacles(sorted(unknown - blocked))
        bad = blocked | unknown
        occupied = eng.occupied() if hasattr(eng, "occupied") else {r: {c} for r, c in eng.pos.items()}
        rep.stopped = self._stop(sorted(r for r, cells in occupied.items() if cells & bad))
        return rep

    def watchdog(self, now: float) -> List[str]:
        """Call every engine tick: stops every robot when snapshots have gone stale."""
        if self.last_healthy_t is None or now - self.last_healthy_t > self.stale_s:
            return self._stop(sorted(self.engine.pos))
        return []
