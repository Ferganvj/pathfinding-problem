"""Virtual robots driving on a map that is still being made, without a window.

Every depth picture goes through the mapper and MapSync; the engine ticks at 10 Hz on
the walk's own clock. Robots start once enough floor is known. A robot that arrives
gets a new goal, preferably on floor that was found recently, so the robots follow the
walk into new space. Space nobody has looked at is UNKNOWN, which robots never enter.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple

from engine import deterministic_planner
from engine.live import LiveEngine
from planner.grid import Grid, distances_to
from world import FREE, UNKNOWN, Snapshot
from world.sync import MapSync

from .mapper import RoomMapper
from .walk import WalkFrame

Cell = Tuple[int, int]


@dataclass
class RoomSettings:
    robots: int = 4
    seed: int = 1
    tick_s: float = 0.1
    speeds: Tuple[int, int] = (3, 5)         # engine ticks per cell
    start_cells: int = 40                    # connected free cells needed before robots start
    rest_s: float = 0.5
    recent_s: float = 6.0                    # floor found this recently is where goals go first
    stale_s: float = 0.5
    trail: int = 400                         # how much of the walk is remembered for drawing


class RoomApp:
    def __init__(self, mapper: Optional[RoomMapper] = None, settings: Optional[RoomSettings] = None, planner=None):
        self.mapper = mapper or RoomMapper()
        self.settings = st = settings or RoomSettings()
        self.planner = planner or deterministic_planner(2000)
        self.rng = random.Random(st.seed)
        self.ids = [f"A{i + 1}" for i in range(st.robots)]
        self.engine: Optional[LiveEngine] = None
        self.sync: Optional[MapSync] = None
        self.snapshot: Optional[Snapshot] = None
        self.frame: Optional[WalkFrame] = None
        self.path: Deque[Tuple[float, float]] = deque(maxlen=st.trail)
        self.found_at: Dict[Cell, float] = {}        # when each free cell became free
        self.arrivals = 0
        self.started: Dict[str, Cell] = {}           # moves started by the last step: robot -> cell
        self._arrived_at: Dict[str, float] = {}
        self._next_tick: Optional[float] = None

    def step(self, f: WalkFrame) -> Snapshot:
        """Take in one depth picture, then let the engine catch up with its time."""
        st = self.settings
        snap = self.mapper.add(f)
        self.snapshot, self.frame = snap, f
        self.started = {}
        if snap.healthy:
            self.path.append((float(f.p[0]), float(f.p[2])))
            free = set(snap.cells(FREE))
            self.found_at = {c: self.found_at.get(c, f.t) for c in free}
        if self.engine is None:
            if snap.healthy:
                self._start(f.t)
            if self.engine is None:
                return snap
        self.sync.apply(snap)
        ticks = 0
        while self._next_tick <= f.t + 1e-9:
            self._next_tick += st.tick_s
            ticks += 1
            if ticks > 5:                            # a long gap in the walk isn't driven through blindly
                self._next_tick = f.t + st.tick_s
                break
            self.sync.watchdog(f.t)
            self._new_goals(f.t)
            before = {r: m[2] for r, m in self.engine.moving.items()}
            self.engine.tick()
            self.started.update({r: m[2] for r, m in self.engine.moving.items() if before.get(r) != m[2]})
        return snap

    def _region(self, start: Cell) -> Dict[Cell, int]:
        """Known free cells that can be reached from `start`, with their distance."""
        blocked = {(x, y) for x in range(self.mapper.cols) for y in range(self.mapper.rows)} - set(self.found_at)
        return distances_to(Grid(self.mapper.rows, self.mapper.cols, blocked), start)

    def _start(self, t: float) -> None:
        st = self.settings
        left: Set[Cell] = set(self.found_at)
        while left:
            region = set(self._region(min(left)))
            left -= region
            if len(region) >= max(st.start_cells, 2 * st.robots):
                picks = self.rng.sample(sorted(region), 2 * st.robots)
                self.engine = LiveEngine(self.mapper.rows, self.mapper.cols, set(), dict(zip(self.ids, picks)),
                                         dict(zip(self.ids, picks[st.robots:])), planner=self.planner,
                                         speeds={r: self.rng.randint(*st.speeds) for r in self.ids},
                                         cut="per-robot", horizon=2)
                self.sync = MapSync(self.engine, stale_s=st.stale_s, tick_s=st.tick_s)
                self._next_tick = t
                return

    def _new_goals(self, t: float) -> None:
        eng, st = self.engine, self.settings
        for r in self.ids:
            lost = eng.goals[r] in self.sync.camera_walls    # something turned out to stand on the goal
            if not lost:
                if eng.pos[r] != eng.goals[r] or r in eng.moving:
                    self._arrived_at.pop(r, None)
                    continue
                if t - self._arrived_at.setdefault(r, t) < st.rest_s:
                    continue
            taken = set(eng.goals.values()) | set(eng.pos.values()) | eng.blocked
            reach = [c for c in self._region(eng.pos[r]) if c not in taken]
            recent = [c for c in reach if t - self.found_at[c] <= st.recent_s]
            if reach and eng.set_goal(r, self.rng.choice(sorted(recent or reach))):
                self.arrivals += not lost
                self._arrived_at.pop(r, None)

    # --- for showing ------------------------------------------------------------------------

    def robot_xy(self, r: str) -> Tuple[float, float]:
        """Where to draw a robot, in cells, part-way through its move."""
        eng = self.engine
        x, y = eng.pos[r]
        if r in eng.moving:
            _, left, (tx, ty) = eng.moving[r]
            a = 1 - left / eng.speeds[r]
            x, y = x + (tx - x) * a, y + (ty - y) * a
        return x + 0.5, y + 0.5

    def counts(self) -> Dict[str, int]:
        s = self.snapshot.states if self.snapshot is not None else None
        return {"free": 0, "blocked": 0} if s is None else \
            {"free": int((s == FREE).sum()), "blocked": int(((s != FREE) & (s != UNKNOWN)).sum())}


def save_plan(mapper: RoomMapper, path, px: int = 8) -> Tuple[int, int]:
    """Save the map as a floor-plan image for the simulator (`--map`). Returns (columns, rows).

    White is free. What wasn't seen is dark like a wall, because nobody knows what is there.
    """
    import cv2
    import numpy as np
    x0, y0, x1, y1 = mapper.known_box()
    s = mapper.states()[y0:y1, x0:x1]
    img = np.where(s == FREE, 255, np.where(s == UNKNOWN, 90, 0)).astype(np.uint8)
    if not cv2.imwrite(str(path), np.kron(img, np.ones((px, px), np.uint8))):
        raise OSError(f"could not write {path}")
    return x1 - x0, y1 - y0
