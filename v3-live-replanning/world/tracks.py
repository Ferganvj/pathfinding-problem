"""Follow moving obstacles and forecast where they will be (M5b).

Input: the cells taken by something that isn't a wall or a known robot, snapshot
by snapshot, which is all a camera gives. Output: for each obstacle that is
clearly moving, which cells it will probably take, and when.

- **Track.** Touching cells form one object. Objects are matched to tracks by
  distance (closest first), and each track runs a constant-velocity Kalman filter
  on the object's centre.
- **Moving or not.** An object counts as moving once it has been seen a few times,
  has travelled a full cell and is still faster than `min_speed`. One whose centre
  hasn't changed for `still_s` has stopped, whatever the filter still says.
  Everything that isn't clearly moving stays an ordinary obstacle.
- **Forecast.** The object's shape is moved along its velocity for `horizon_s`. The
  taken area grows with the filter's own position uncertainty, up to
  `max_growth` cells. The forecast ends at the edge of the grid, and stops moving
  at a wall: people don't walk through walls, and which way they turn is unknown.

A forecast is a guess. It is only used to plan; whether a robot may enter a cell
is always decided on what is seen now (engine/live.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import AbstractSet, Dict, Iterable, List, Set, Tuple

import numpy as np

Cell = Tuple[int, int]
Window = Tuple[Cell, float, float]              # cell, taken from, taken until (seconds from now)


@dataclass
class TrackParams:
    horizon_s: float = 1.5
    step_s: float = 0.1              # time resolution of the forecast
    gate_cells: float = 2.5          # an object further than this from a track's prediction is another one
    lost_s: float = 0.5              # drop a track not seen for this long
    min_seen: int = 4
    min_speed: float = 0.4           # cells per second
    still_s: float = 0.7
    accel: float = 0.5               # process noise: how much speed drifts, cells/s per √s
    meas_std: float = 0.35           # cells; a centre computed from whole cells is this rough
    turn_cells: float = 0.9          # this far off its prediction, an obstacle has turned or stopped: relearn its speed
    max_growth: float = 0.3          # cells


@dataclass
class Track:
    id: int
    x: np.ndarray                    # [cx, cy, vx, vy] in cells and cells per second
    P: np.ndarray
    t: float                         # time of the last update
    cells: Set[Cell]
    origin: Tuple[float, float]
    centre: Tuple[float, float]      # last measured centre
    changed_t: float                 # when the measured centre last changed
    seen: int = 1
    travelled: float = 0.0
    moving: bool = False

    @property
    def velocity(self) -> Tuple[float, float]:
        return float(self.x[2]), float(self.x[3])

    @property
    def speed(self) -> float:
        return float(np.hypot(self.x[2], self.x[3]))


@dataclass
class Forecast:
    moving: Set[Cell] = field(default_factory=set)      # cells taken right now by moving obstacles
    windows: List[Window] = field(default_factory=list)


def group_cells(cells: Iterable[Cell]) -> List[Set[Cell]]:
    """Groups of touching cells, diagonals included."""
    left, out = set(cells), []
    while left:
        stack = [min(left)]
        left.discard(stack[0])
        group = set(stack)
        while stack:
            x, y = stack.pop()
            for n in [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]:
                if n in left:
                    left.discard(n)
                    group.add(n)
                    stack.append(n)
        out.append(group)
    return out


class Tracker:
    def __init__(self, rows: int, cols: int, params: TrackParams | None = None):
        self.rows, self.cols = rows, cols
        self.p = params or TrackParams()
        self.tracks: List[Track] = []
        self._next_id = 1

    # --- tracking ---------------------------------------------------------------------

    def update(self, cells: Iterable[Cell], t: float) -> List[Track]:
        """Take one snapshot (time in seconds). Returns the tracks seen in it."""
        p = self.p
        objects = [(g, tuple(float(v) for v in np.mean(sorted(g), axis=0))) for g in group_cells(cells)]
        for tr in self.tracks:
            self._advance(tr, t)
        pairs = sorted((float(np.hypot(tr.x[0] - c[0], tr.x[1] - c[1])), i, j)
                       for i, tr in enumerate(self.tracks) for j, (_, c) in enumerate(objects))
        used_t, used_o, seen = set(), set(), []
        for d, i, j in pairs:
            if d > p.gate_cells or i in used_t or j in used_o:
                continue
            used_t.add(i)
            used_o.add(j)
            self._measure(self.tracks[i], *objects[j], t)
            seen.append(self.tracks[i])
        for j, (g, c) in enumerate(objects):
            if j not in used_o:
                tr = Track(self._next_id, np.array([c[0], c[1], 0.0, 0.0]),
                           np.diag([p.meas_std ** 2] * 2 + [4.0] * 2), t, set(g), c, c, t)
                self._next_id += 1
                self.tracks.append(tr)
                seen.append(tr)
        self.tracks = [tr for tr in self.tracks if tr in seen or t - tr.t <= p.lost_s]
        self._now = t
        return seen

    def _advance(self, tr: Track, t: float) -> None:
        dt = max(0.0, t - getattr(self, "_now", t))
        if dt:
            tr.x, tr.P = self._predict(tr, dt)

    def _predict(self, tr: Track, dt: float):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.p.accel ** 2
        Q = np.zeros((4, 4))
        for i in (0, 1):
            Q[i, i], Q[i, i + 2], Q[i + 2, i], Q[i + 2, i + 2] = (q * dt ** 3 / 3, q * dt ** 2 / 2,
                                                                 q * dt ** 2 / 2, q * dt)
        return F @ tr.x, F @ tr.P @ F.T + Q

    def _measure(self, tr: Track, cells: Set[Cell], c: Tuple[float, float], t: float) -> None:
        p = self.p
        H = np.eye(2, 4)
        S = H @ tr.P @ H.T + np.eye(2) * p.meas_std ** 2
        if tr.moving and np.hypot(*(np.array(c) - tr.x[:2])) > p.turn_cells:
            tr.P = np.diag([p.meas_std ** 2] * 2 + [4.0] * 2)
            S = H @ tr.P @ H.T + np.eye(2) * p.meas_std ** 2
            tr.x[:2] = tr.centre
            tr.x[2:] = 0.0
            tr.origin, tr.travelled = tr.centre, 0.0      # must travel a cell again to count as moving
        K = tr.P @ H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ (np.array(c) - H @ tr.x)
        tr.P = (np.eye(4) - K @ H) @ tr.P
        if c != tr.centre:
            tr.centre, tr.changed_t = c, t
        tr.travelled = max(tr.travelled, float(np.hypot(c[0] - tr.origin[0], c[1] - tr.origin[1])))
        tr.cells, tr.t = set(cells), t
        tr.seen += 1
        tr.moving = (tr.seen >= p.min_seen and tr.travelled >= 1.0 and tr.speed >= p.min_speed
                     and t - tr.changed_t <= p.still_s)
        if t - tr.changed_t > p.still_s:                  # stopped: it must set off again to count as moving
            tr.origin, tr.travelled = c, 0.0

    # --- forecasting -------------------------------------------------------------------

    def forecast(self, walls: AbstractSet[Cell] = frozenset(), age_s: float = 0.0) -> Forecast:
        """What the moving obstacles seen in the last snapshot will probably do.

        `age_s`: how old that snapshot is; the forecast starts that much later.
        """
        out = Forecast()
        for tr in self.tracks:
            if tr.moving and tr.t == self._now:
                out.moving |= tr.cells
                out.windows += self._windows(tr, walls, age_s)
        return out

    def _windows(self, tr: Track, walls, age_s: float) -> List[Window]:
        p = self.p
        # Start from what was measured (the cells), move it with the filtered velocity.
        v = np.array(tr.velocity)
        spans: Dict[Cell, List[float]] = {c: [0.0, p.step_s] for c in tr.cells}
        out: List[Window] = []
        shift, blocked = np.zeros(2), False
        for i in range(1, int(round(p.horizon_s / p.step_s)) + 1):
            dt = i * p.step_s
            if not blocked:
                nxt = v * (dt + age_s)
                centre = np.array(tr.centre) + nxt
                ahead = (int(round(centre[0])), int(round(centre[1])))
                if not (0 <= ahead[0] < self.cols and 0 <= ahead[1] < self.rows):
                    break                                  # it has left, or it turns: unknown
                if ahead in walls:
                    blocked = True
                else:
                    shift = nxt
            Pp = self._predict(tr, dt + age_s)[1]
            sigma = float(np.sqrt(max(Pp[0, 0], Pp[1, 1])))
            taken = self._cover(tr.cells, shift, min(p.max_growth, sigma))
            for c in taken - set(walls):
                if c in spans and spans[c][1] >= dt - 1.5 * p.step_s:
                    spans[c][1] = dt + p.step_s
                else:
                    if c in spans:
                        out.append((c, *spans[c]))
                    spans[c] = [dt, dt + p.step_s]
        return out + [(c, a, b) for c, (a, b) in spans.items()]

    def _cover(self, cells: Set[Cell], shift, growth: float) -> Set[Cell]:
        """Cells the shape reaches when moved by `shift`: those within half a cell plus `growth`."""
        r = 0.5 + growth
        out = set()
        for x, y in cells:
            cx, cy = x + shift[0], y + shift[1]
            for gx in range(int(np.ceil(cx - r)), int(np.floor(cx + r)) + 1):
                for gy in range(int(np.ceil(cy - r)), int(np.floor(cy + r)) + 1):
                    if 0 <= gx < self.cols and 0 <= gy < self.rows:
                        out.add((gx, gy))
        return out


def grow(cells: Iterable[Cell], margin: int) -> Set[Cell]:
    """The cells plus everything within `margin` steps (no diagonals)."""
    out = set(cells)
    for _ in range(margin):
        out |= {(x + dx, y + dy) for x, y in out for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    return out


def in_ticks(fc: Forecast, tick_s: float, margin: int = 0) -> Tuple[Set[Cell], List[Tuple[Cell, int, int]]]:
    """A forecast as `LiveEngine.set_obstacles` takes it: (cells taken now, [(cell, from tick, until tick)])."""
    spans: Dict[Cell, List[List[int]]] = {}
    for cell, a, b in fc.windows:
        lo, hi = int(np.floor(a / tick_s + 1e-6)), int(np.ceil(b / tick_s - 1e-6))
        for c in grow([cell], margin):
            spans.setdefault(c, []).append([lo, hi])
    out = []
    for c in sorted(spans):
        merged: List[List[int]] = []
        for lo, hi in sorted(spans[c]):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        out += [(c, lo, hi) for lo, hi in merged]
    return grow(fc.moving, margin), out
