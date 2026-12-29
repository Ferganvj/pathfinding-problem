"""Apply perception snapshots to the replanning engine.

- BLOCKED cells become walls (only walls this sync added are ever removed again,
  so walls from a loaded map stay put).
- UNKNOWN cells (a hand, a hidden robot) become temporary obstacles: robots avoid
  them while they last, as they do the walking person in the simulator.
- With `predict=True`, things that clearly move are followed (world/tracks.py) and
  passed on with a forecast of where they are heading, so plans avoid their path
  instead of only where they are now. A moving hand shows up as a mix of UNKNOWN
  (its edges, where the image changes) and BLOCKED (its middle, where it doesn't),
  so the tracker gets everything seen in this frame, except what has been BLOCKED
  for `SETTLED_S`: that is a box, also when a hand passes over or beside it. The
  cells of a moving thing, and those it has just left, then count as its cells and
  not as walls. Robots still don't enter them; the rules below don't change.
- Real robots the camera sees, but the engine doesn't plan for, are obstacles too
  (`robots_as_obstacles`; in M5 the engine's robots are virtual).
- A robot whose own cell, or the cell it is moving into, turns BLOCKED or UNKNOWN
  is stopped: it doesn't start another move until a later snapshot lifts that,
  however long the next one takes to come. No other robot may follow it into that
  cell either.
- An unhealthy snapshot, or none for `stale_s` seconds, stops every robot. The map
  is left as it was: nothing new can be trusted, and robots aren't moving anyway.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from . import BLOCKED, UNKNOWN, Snapshot
from .tracks import Tracker, in_ticks

Cell = Tuple[int, int]


SETTLED_S = 1.0                 # BLOCKED for this long: something that was put down
TRAIL_S = 0.7                   # how long cells a moving thing has left still count as its own
TRAIL_CLEAR_S = 0.4             # about how long the camera's filter takes to free them


@dataclass
class SyncReport:
    added: List[Cell] = field(default_factory=list)
    removed: List[Cell] = field(default_factory=list)
    unknown: int = 0
    stopped: List[str] = field(default_factory=list)
    note: str = ""


class MapSync:
    def __init__(self, engine, stale_s: float = 0.5, robots_as_obstacles: bool = True,
                 predict: bool = False, tick_s: float = 0.1, own_markers=()):
        self.engine = engine
        self.stale_s = stale_s
        self.robots_as_obstacles = robots_as_obstacles
        self.own_markers = set(own_markers)             # robots the engine itself drives: not obstacles
        self.camera_walls: Set[Cell] = set()
        self.last_healthy_t: Optional[float] = None
        self.stops = 0
        self.predict = predict                          # may be switched at any time
        self.tick_s = tick_s
        self.tracker = Tracker(engine.rows, engine.cols)
        self._since: Dict[Cell, float] = {}             # when each BLOCKED cell became so
        self._trail: Dict[Cell, float] = {}             # when a moving thing was last in a cell

    def _stop(self, robots) -> List[str]:
        out = list(robots)
        self.engine.halt(out)
        self.stops += bool(out)
        return out

    def apply(self, snap: Snapshot, now: Optional[float] = None) -> SyncReport:
        """`now`: the time on the snapshot's clock, so a forecast can allow for the snapshot's age."""
        eng = self.engine
        if (snap.rows, snap.cols) != (eng.rows, eng.cols):
            raise ValueError(f"snapshot grid {snap.cols}×{snap.rows} doesn't match the engine's {eng.cols}×{eng.rows}")
        if not snap.healthy:
            return SyncReport(stopped=self._stop(sorted(eng.pos)), note=snap.note or "camera unhealthy")
        self.last_healthy_t = snap.t
        blocked = set(snap.cells(BLOCKED))
        unknown = set(snap.cells(UNKNOWN))
        moving, windows = self._follow(snap, blocked, unknown, now)
        bad = blocked | unknown
        if self.robots_as_obstacles:
            blocked |= {r.cell for m, r in snap.robots.items() if m not in self.own_markers}
            bad |= blocked
        blocked, unknown = blocked - moving, unknown - moving
        rep = SyncReport(unknown=len(unknown))
        rep.removed = eng.remove_walls(sorted(self.camera_walls - blocked))
        self.camera_walls -= set(rep.removed)
        rep.added = eng.add_walls(sorted(blocked - eng.walls))
        self.camera_walls |= set(rep.added)
        eng.set_obstacles(sorted(unknown - blocked), sorted(moving), windows)
        occupied = eng.occupied() if hasattr(eng, "occupied") else {r: {c} for r, c in eng.pos.items()}
        eng.keep_out(sorted(bad & set().union(*occupied.values())) if occupied else [])
        rep.stopped = self._stop(sorted(r for r, cells in occupied.items() if cells & bad))
        return rep

    def _follow(self, snap: Snapshot, blocked: Set[Cell], unknown: Set[Cell], now: Optional[float]):
        """The cells of moving things, and their forecast. Both empty without `predict`."""
        self._since = {c: self._since.get(c, snap.t) for c in blocked}
        settled = {c for c, t in self._since.items() if snap.t - t >= SETTLED_S and c not in self._trail}
        if snap.seen_now is None:
            seen = set(unknown)
        else:
            ys, xs = np.nonzero(snap.seen_now)
            seen = {(int(x), int(y)) for x, y in zip(xs, ys)}
        self.tracker.update(seen - settled, snap.t)      # also when switched off, so switching it on works at once
        fc = self.tracker.forecast(self.engine.walls & settled, max(0.0, now - snap.t) if now is not None else 0.0)
        self._trail = {c: t for c, t in self._trail.items() if snap.t - t <= TRAIL_S}
        self._trail.update({c: snap.t for c in fc.moving})
        if not self.predict:
            return set(), []
        robots = {r.cell for r in snap.robots.values()}
        near = {(x + dx, y + dy) for x, y in fc.moving for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        own = ((blocked | unknown) & (near | set(self._trail))) - settled - robots
        moving, windows = in_ticks(fc, self.tick_s)
        clear = max(1, round(TRAIL_CLEAR_S / self.tick_s))
        return moving | own, windows + [(c, 0, clear) for c in sorted(own - fc.moving)]

    def watchdog(self, now: float) -> List[str]:
        """Call every engine tick: stops every robot when snapshots have gone stale."""
        if self.last_healthy_t is None or now - self.last_healthy_t > self.stale_s:
            return self._stop(sorted(self.engine.pos))
        return []
