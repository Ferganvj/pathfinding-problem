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

import numpy as np

from engine import deterministic_planner
from engine.live import LiveEngine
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
    goals: str = "recent"                    # or "ahead": in front of the phone, so the robots stay in the picture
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
        self._sent_at: Dict[str, float] = {}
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
        out, todo = {start: 0}, deque([start])
        while todo:
            x, y = c = todo.popleft()
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n in self.found_at and n not in out:
                    out[n] = out[c] + 1
                    todo.append(n)
        return out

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
            if st.goals == "ahead" and not lost and self._behind(eng.goals[r]):
                lost = t - self._sent_at.get(r, -9.0) > 1.5  # the phone has walked past it
            if not lost:
                if eng.pos[r] != eng.goals[r] or r in eng.moving:
                    self._arrived_at.pop(r, None)
                    continue
                if t - self._arrived_at.setdefault(r, t) < st.rest_s:
                    continue
            taken = set(eng.goals.values()) | set(eng.pos.values()) | eng.blocked
            reach = [c for c in self._region(eng.pos[r]) if c not in taken]
            if st.goals == "ahead":
                recent = [c for c in reach if self._ahead(c)]
            else:
                recent = [c for c in reach if t - self.found_at[c] <= st.recent_s]
            if reach and eng.set_goal(r, self.rng.choice(sorted(recent or reach))):
                self.arrivals += not lost
                self._sent_at[r] = t
                self._arrived_at.pop(r, None)

    def _from_phone(self, c: Cell) -> Tuple[float, float]:
        """How far ahead of the phone and how far to its side a cell is, in metres."""
        f, m = self.frame, self.mapper
        x = m.origin[0] + (c[0] + 0.5) * m.params.cell - f.p[0]
        z = m.origin[1] + (c[1] + 0.5) * m.params.cell - f.p[2]
        a = f.R[[0, 2], 2]                           # where the phone looks, or where the walk is going
        if len(self.path) > 15:
            walked = np.array(self.path[-1]) - np.array(self.path[-15])
            a = walked if np.linalg.norm(walked) > 0.4 else a
        a = a / max(1e-6, float(np.linalg.norm(a)))
        return float(a[0] * x + a[1] * z), float(a[0] * z - a[1] * x)

    def _ahead(self, c: Cell) -> bool:
        far, side = self._from_phone(c)
        return 1.2 < far < 3.5 and abs(side) < 0.45 * far

    def _behind(self, c: Cell) -> bool:
        return self._from_phone(c)[0] < 0.3

    # --- for showing ------------------------------------------------------------------------

    def robot_xy(self, r: str, t: Optional[float] = None) -> Tuple[float, float]:
        """Where to draw a robot, in cells, part-way through its move. With a time, also between ticks."""
        eng = self.engine
        x, y = eng.pos[r]
        if r in eng.moving:
            _, left, (tx, ty) = eng.moving[r]
            since = 0.0 if t is None else min(1.0, max(0.0, 1 - (self._next_tick - t) / self.settings.tick_s))
            a = 1 - (left - since) / eng.speeds[r]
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
