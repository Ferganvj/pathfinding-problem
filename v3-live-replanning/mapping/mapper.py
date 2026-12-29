"""Turn a walk into a floor map: free, in the way, or not seen yet.

For every depth picture:

1. Turn each pixel into a point in the room, using the phone's pose. Readings with low
   confidence or from too far away are dropped.
2. Find the floor: the lowest large flat surface. Its height is followed as the walk
   goes on, because the phone's idea of height creeps.
3. Sort the points by height above it: floor; in the way (up to the robot's height);
   or above the robot, which doesn't matter: it can drive under a table.
   Points clearly below the floor are stairs or a ledge, and count as in the way.
4. Collect the evidence in 5 cm squares. Something in the way counts up; seeing bare
   floor in the same square counts down, so a person who walked past fades again.

A cell for the planner covers several squares. It is FREE only if the floor itself was
seen in every one of them and nothing stands in any: a look past it isn't enough.
Everything else that isn't BLOCKED is UNKNOWN, and robots never enter that.

The map doesn't correct the phone's sideways drift (see docs/mapping.md).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from world import BLOCKED, FREE, UNKNOWN, Snapshot

from .walk import WalkFrame


@dataclass
class MapperParams:
    cell: float = 0.25                # metres; the planner's cells
    square: float = 0.05              # metres; the squares evidence is collected in
    size: float = 16.0                # metres; the map is this wide and deep, centred on the start, unless
                                      # the mapper is told which area to cover
    below: float = 2.0                # this many times the floor's tolerance below it is a drop
    robot_height: float = 0.30        # what is higher than this above the floor isn't in the way
    min_confidence: int = 1
    max_range: float = 4.0
    floor_tol: float = 0.04           # a point this close to the floor is floor, at no distance …
    floor_tol_per_m: float = 0.012    # … and this much more per metre from the phone
    min_points: int = 2               # points in one square, in one picture, to count as something
    hits: int = 3                     # pictures that must agree before a square is in the way
    max_hits: int = 10                # evidence is capped, so things that left fade after this many looks
    seen_share: float = 1.0           # share of a cell's squares where the floor must have been seen
    max_speed: float = 3.0            # m/s; faster than this is the phone losing its place
    stride: int = 2                   # use every second pixel
    follow_slope: bool = False        # the floor may slope, as a street does; otherwise it is level
    max_slope: float = 0.15           # 15 cm per metre


class RoomMapper:
    def __init__(self, params: Optional[MapperParams] = None,
                 area: Optional[Tuple[float, float, float, float]] = None):
        """`area`: x0, z0, x1, z1 in metres, if it is known where the walk goes."""
        self.params = pr = params or MapperParams()
        self.per_cell = int(round(pr.cell / pr.square))
        if abs(self.per_cell * pr.square - pr.cell) > 1e-6:
            raise ValueError("a cell must be a whole number of squares")
        self.rows = self.cols = int(round(pr.size / pr.cell))
        self.origin: Optional[np.ndarray] = None         # world x, z of the map's corner
        if area is not None:
            self.origin = np.array(area[:2], float)
            self.cols = max(1, int(np.ceil((area[2] - area[0]) / pr.cell)))
            self.rows = max(1, int(np.ceil((area[3] - area[1]) / pr.cell)))
        squares = (self.rows * self.per_cell, self.cols * self.per_cell)
        self.hit = np.zeros(squares, np.int16)
        self.floor_seen = np.zeros(squares, bool)
        self.floor: Optional[float] = None               # height of the floor in the world, below the phone
        self.slope = np.zeros(2)                         # how much it rises per metre along x and z
        self._slopes_seen = 0
        self._at = np.zeros(2)                           # where below the phone is
        self.frame = 0
        self.cut_off = 0                                 # pictures that showed a lot beyond the map's edge
        self.jumps = 0                                   # times the phone lost its place
        self._heights = np.zeros(400)                    # flat points by height below the phone, 2 cm bins
        self._last: Optional[Tuple[float, np.ndarray]] = None

    # --- the floor -------------------------------------------------------------------------

    def _find_floor(self, below: np.ndarray, level: np.ndarray, p_y: float) -> None:
        """Until the floor is known: collect level points by how far below the phone they are."""
        b = below[level & (below > 0.5) & (below < 2.5)]
        self._heights += np.bincount((b / 0.02).astype(int), minlength=400)[:400]
        h = np.convolve(self._heights, np.ones(3), mode="same")
        if h.max() < 3000:
            return
        peaks = [i for i in range(1, 399) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] > 0.2 * h.max()]
        i = peaks[-1]                                    # the lowest one: tables are higher
        near = b[np.abs(b - (i + 0.5) * 0.02) < 0.05]
        if len(near) > 200:                              # this picture shows it, so measure it here
            self.floor = p_y - float(np.median(near))

    def height_at(self, x, z):
        """Height of the floor at a place, from its height and slope below the phone."""
        return self.floor + self.slope[0] * (x - self._at[0]) + self.slope[1] * (z - self._at[1])

    def _follow_slope(self, f: WalkFrame) -> None:
        """Take the slope from which way the ground faces, averaged over many pictures.

        Not from fitting a plane to its height: next to a kerb, that plane tilts until it
        touches both the pavement and the road, and the road then counts as floor.
        """
        d, g = f.depth[::4, ::4], 4                          # far apart enough to see past the noise
        ok = (d > 0.3) & (d < self.params.max_range) & (f.confidence[::4, ::4] >= self.params.min_confidence)
        v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]] * 4.0 + 0.5
        w = np.stack([(u - f.K[0, 2]) / f.K[0, 0] * d, (v - f.K[1, 2]) / f.K[1, 1] * d, d], -1) @ f.R.T + f.p
        r = 2 * g
        a = w[g:-g, r:] - w[g:-g, :-r]
        b = w[r:, g:-g] - w[:-r, g:-g]
        good = ok[g:-g, r:] & ok[g:-g, :-r] & ok[r:, g:-g] & ok[:-r, g:-g] & ok[g:-g, g:-g]
        c = w[g:-g, g:-g]
        good &= np.abs(c[..., 1] - self.height_at(c[..., 0], c[..., 2])) < 0.15
        n = np.cross(a, b)[good]
        n = n[np.abs(n[:, 1]) > 1e-9]
        rise = -n[:, [0, 2]] / n[:, 1:2]
        rise = rise[np.linalg.norm(rise - self.slope, axis=1) < 0.35]
        if len(rise) < 150:
            return
        self._slopes_seen += 1
        self.slope = self.slope + max(0.04, 1 / self._slopes_seen) * (np.median(rise, axis=0) - self.slope)
        steep = float(np.linalg.norm(self.slope))
        if steep > self.params.max_slope:
            self.slope = self.slope * self.params.max_slope / steep

    # --- one picture -----------------------------------------------------------------------

    def add(self, f: WalkFrame) -> Snapshot:
        t0 = time.perf_counter()
        pr = self.params
        self.frame += 1
        if self.origin is None:
            self.origin = f.p[[0, 2]] - pr.size / 2
        if self._last is not None:
            dt = max(1e-3, f.t - self._last[0])
            if np.linalg.norm(f.p - self._last[1]) > max(0.15, pr.max_speed * dt):
                self.jumps += 1
                self._last = (f.t, f.p)
                return self._snapshot(f.t, t0, healthy=False, note="the phone lost its place")
        self._last = (f.t, f.p)

        k = pr.stride
        z = f.depth[::k, ::k]
        v, u = np.mgrid[0:f.depth.shape[0]:k, 0:f.depth.shape[1]:k]
        cam = np.stack([(u + 0.5 - f.K[0, 2]) / f.K[0, 0] * z, (v + 0.5 - f.K[1, 2]) / f.K[1, 1] * z, z], axis=-1)
        world = cam @ f.R.T + f.p
        ok = (z > 0.1) & (z < pr.max_range) & (f.confidence[::k, ::k] >= pr.min_confidence)

        # which points lie on something level, from their neighbours two pixels away
        a = np.zeros_like(world)
        b = np.zeros_like(world)
        a[:, 2:-2] = world[:, 4:] - world[:, :-4]
        b[2:-2] = world[4:] - world[:-4]
        nrm = np.cross(a, b)
        length = np.linalg.norm(nrm, axis=-1)
        level = ok & (length > 1e-9) & (np.abs(nrm[..., 1]) > 0.9 * length)

        if self.floor is None:
            self._find_floor((f.p[1] - world[..., 1])[ok], level[ok], float(f.p[1]))
            if self.floor is None:
                return self._snapshot(f.t, t0, healthy=False, note="looking for the floor")
            self._at = f.p[[0, 2]].copy()
        self.floor = self.height_at(f.p[0], f.p[2])
        self._at = f.p[[0, 2]].copy()
        up = world[..., 1] - self.height_at(world[..., 0], world[..., 2])
        near = level & (np.abs(up) < 0.08)
        if near.sum() > 300:
            self.floor += 0.2 * float(np.median(up[near]))
            if pr.follow_slope:
                self._follow_slope(f)
            up = world[..., 1] - self.height_at(world[..., 0], world[..., 2])

        tol = pr.floor_tol + pr.floor_tol_per_m * z
        is_floor = ok & (np.abs(up) <= tol)
        in_way = ok & (((up > tol) & (up < pr.robot_height)) | (up < -pr.below * tol))

        rows, n = self.hit.shape
        ij = np.floor((world[..., [0, 2]] - self.origin) / pr.square).astype(int)
        inside = (ij >= 0).all(axis=-1) & (ij < (n, rows)).all(axis=-1)
        self.cut_off += int((is_floor & ~inside).sum()) > 200
        flat = ij[..., 1] * n + ij[..., 0]
        something = np.bincount(flat[in_way & inside], minlength=rows * n).reshape(rows, n) >= pr.min_points
        bare = (np.bincount(flat[is_floor & inside], minlength=rows * n).reshape(rows, n) > 0) & ~something
        self.hit[something] = np.minimum(self.hit[something] + 1, pr.max_hits)
        self.hit[bare] = np.maximum(self.hit[bare] - 1, 0)
        self.floor_seen |= bare
        return self._snapshot(f.t, t0)

    # --- the map ---------------------------------------------------------------------------

    def states(self) -> np.ndarray:
        """(rows, cols) of FREE, BLOCKED and UNKNOWN."""
        k, r, c = self.per_cell, self.rows, self.cols
        in_way = (self.hit >= self.params.hits).reshape(r, k, c, k).any(axis=(1, 3))
        doubt = (self.hit > 0).reshape(r, k, c, k).any(axis=(1, 3))
        seen = self.floor_seen.reshape(r, k, c, k).mean(axis=(1, 3))
        out = np.full((r, c), UNKNOWN, np.uint8)
        out[(seen >= self.params.seen_share) & ~doubt] = FREE
        out[in_way] = BLOCKED
        return out

    def _snapshot(self, t: float, t0: float, healthy: bool = True, note: str = "") -> Snapshot:
        s = self.states()
        # nothing here is followed as a moving thing: unseen space isn't something that moves
        return Snapshot(t=t, frame=self.frame, states=s, healthy=healthy, note=note,
                        seen_now=np.zeros(s.shape, bool), timings={"total": time.perf_counter() - t0})

    def cell_of(self, x: float, z: float) -> Tuple[int, int]:
        c = np.floor((np.array([x, z]) - self.origin) / self.params.cell).astype(int)
        return int(c[0]), int(c[1])

    def known_box(self, margin: int = 1) -> Tuple[int, int, int, int]:
        """x0, y0, x1, y1 (end not included) around everything seen, in cells."""
        ys, xs = np.nonzero(self.states() != UNKNOWN)
        if len(xs) == 0:
            return 0, 0, self.cols, self.rows
        return (max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
                min(self.cols, int(xs.max()) + 1 + margin), min(self.rows, int(ys.max()) + 1 + margin))


def outdoors(**more) -> MapperParams:
    """For a street: it may slope, a kerb is a drop, and only what is near is trusted."""
    return MapperParams(**{**dict(follow_slope=True, below=1.2, max_range=3.0), **more})


def around(positions: np.ndarray, margin: float = 4.5) -> Tuple[float, float, float, float]:
    """The area a walk can see, from the phone's positions (x, y, z)."""
    lo, hi = positions[:, [0, 2]].min(axis=0) - margin, positions[:, [0, 2]].max(axis=0) + margin
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def score(mapper: RoomMapper, room, samples: int = 7) -> dict:
    """Compare the map with the true room, for cells inside its walls.

    A cell is truly in the way if at least 5 % of it is covered. `missed` is the dangerous
    mistake: a cell called free that has something standing in it.
    """
    pr = mapper.params
    q = (np.arange(samples) + 0.5) / samples
    xs = mapper.origin[0] + (np.arange(mapper.cols)[:, None] + q) * pr.cell
    zs = mapper.origin[1] + (np.arange(mapper.rows)[:, None] + q) * pr.cell
    x, z = np.meshgrid(xs.ravel(), zs.ravel())
    cover = room.in_the_way(x, z, pr.robot_height).reshape(mapper.rows, samples, mapper.cols, samples).mean(axis=(1, 3))
    s = mapper.states()
    inside = cover < 1.0                                  # at least partly inside the room
    truly = cover >= 0.05
    return {"cells": int(inside.sum()), "truly_free": int((~truly).sum()), "truly_blocked": int((truly & inside).sum()),
            "missed": int((truly & (s == FREE)).sum()), "false": int((~truly & (s == BLOCKED)).sum()),
            "free_found": int((~truly & (s == FREE)).sum()), "free_unseen": int((~truly & (s == UNKNOWN)).sum()),
            "missed_cover": sorted(round(float(c), 2) for c in cover[truly & (s == FREE)])}
