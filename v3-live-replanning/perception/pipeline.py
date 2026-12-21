"""Classical perception: camera frame in, snapshot of the grid out.

Per frame:
1. Find the ArUco markers: the four corner markers give the table pose
   (perception/table.py), the rest are robots.
2. Robots: each marker's centre is back-projected onto the plane at the robot's
   height (parallax correction), which gives its cell.
3. Warp the frame to a top-down view of the grid (one remap, lens distortion
   included) and compare it with a reference photo of the empty table. Robots are
   masked out first, using their footprint and where their top appears from the
   camera's viewpoint. Overall brightness is normalised, so slow lighting drift
   doesn't read as obstacles.
4. Compare with the previous frame too: cells where something is moving (a hand)
   become UNKNOWN rather than BLOCKED.
5. Each cell's observation goes through the time filter (perception/cells.py).
6. A robot whose marker was seen recently but not now (hidden by a hand, glare)
   makes the cells around it UNKNOWN.

The reference photo is taken only when the table is empty (`capture_reference`)
and refreshed only after checking that it still is (`refresh_reference`):
adaptive background models slowly learn a box that stays put, which is exactly
what must not happen here.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from world import BLOCKED, FREE, UNKNOWN, RobotSeen, Snapshot

from .cells import CLEAR, MOVING, OCCUPIED, CellFilter, FilterParams, inflate
from .rig import CameraModel, TableSpec, aruco_dictionary, pixels_to_plane
from .table import TableTracker, topdown_maps


@dataclass
class DetectParams:
    px_per_mm: float = 1.0
    blur_px: int = 5
    l_weight: float = 0.5             # lightness counts half: shadows mostly change lightness
    diff_thresh: float = 20.0         # Lab distance (8-bit Lab units) for "differs from the empty table"
    clear_frac: float = 0.01          # a cell is "clear" below this share of differing pixels, else "occupied"
    motion_thresh: float = 14.0       # Lab distance between consecutive frames for "moving"
    motion_frac: float = 0.03
    robot_margin_mm: float = 6.0
    lost_window_s: float = 2.0        # a robot unseen for longer is no longer treated as hidden
    inflate_cells: int = 0


class Perception:
    def __init__(self, spec: TableSpec, cam: CameraModel, params: DetectParams = DetectParams(),
                 filt: FilterParams = FilterParams()):
        self.spec, self.cam, self.p = spec, cam, params
        self.tracker = TableTracker(spec, cam)
        dp = cv2.aruco.DetectorParameters()
        dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(aruco_dictionary(), dp)
        self.filter = CellFilter(spec.rows, spec.cols, filt)
        self.reference: Optional[np.ndarray] = None        # top-down Lab float32 of the empty table
        self.reference_bgr: Optional[np.ndarray] = None    # the same, as an image (saved with the rig)
        self._maps = None
        self._prev_lab: Optional[np.ndarray] = None
        self._prev_mask: Optional[np.ndarray] = None
        self._last_seen: Dict[int, Tuple[float, Tuple[float, float]]] = {}
        self.last_obs: Optional[np.ndarray] = None
        self.last_topdown: Optional[np.ndarray] = None
        self.frame_no = 0
        k = np.ones((3, 3), np.uint8)
        self._kernel = k

    # --- pieces ------------------------------------------------------------------------

    def markers(self, frame) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        table, robots = {}, {}
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                i = int(i)
                if i in self.spec.corner_ids:
                    table[i] = c.reshape(4, 2)
                elif i in self.spec.robot_ids:
                    robots[i] = c.reshape(4, 2)
        return table, robots

    def _topdown_lab(self, frame) -> np.ndarray:
        td = cv2.remap(frame, self._maps[0], self._maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.last_topdown = td
        return self._lab(td)

    def _lab(self, topdown_bgr) -> np.ndarray:
        b = self.p.blur_px
        return cv2.cvtColor(cv2.GaussianBlur(topdown_bgr, (b, b), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    def set_reference_image(self, topdown_bgr: np.ndarray) -> None:
        """Use a saved top-down reference (from `reference_bgr`), e.g. loaded from reference.png."""
        s, k = self.spec, self.p.px_per_mm
        want = (int(round(s.height_mm * k)), int(round(s.width_mm * k)))
        if topdown_bgr.shape[:2] != want:
            raise ValueError(f"reference is {topdown_bgr.shape[1]}×{topdown_bgr.shape[0]} px, expected {want[1]}×{want[0]}")
        self.reference_bgr = topdown_bgr.copy()
        self.reference = self._lab(topdown_bgr)
        self.filter.reset()

    def _robot_mask(self, centres: Iterable[Tuple[float, float]]) -> np.ndarray:
        """Where robots appear in the top-down view: their footprint and the shadow of their top.

        Seen from the camera, a robot's top projects onto the table further from the
        camera than its footprint, by the parallax factor H / (H - h).
        """
        s, p = self.spec, self.p
        k = p.px_per_mm
        shape = (int(round(s.height_mm * k)), int(round(s.width_mm * k)))
        mask = np.zeros(shape, np.uint8)
        C = self.tracker.pose.centre
        Hc = -C[2]
        f = Hc / (Hc - s.robot_height_mm)
        r = s.robot_radius_mm + p.robot_margin_mm
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        circle = np.stack([np.cos(ang), np.sin(ang)], 1)
        for (x, y) in centres:
            top = np.array([C[0] + (x - C[0]) * f, C[1] + (y - C[1]) * f])
            pts = np.concatenate([np.array([x, y]) + circle * r, top + circle * r * f])
            hull = cv2.convexHull((pts * k).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
        return mask.astype(bool)

    def _cell_fraction(self, mask: np.ndarray) -> np.ndarray:
        return cv2.resize(mask.astype(np.float32), (self.spec.cols, self.spec.rows), interpolation=cv2.INTER_AREA)

    def _lab_distance(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = a - b
        d[..., 0] *= self.p.l_weight
        return np.sqrt((d * d).sum(-1))

    @staticmethod
    def _gain(cur: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> float:
        L, Lr = cur[..., 0][valid], ref[..., 0][valid]
        ok = Lr > 20
        if ok.sum() < 100:
            return 1.0
        return float(np.clip(np.median(L[ok] / Lr[ok]), 0.5, 1.5))

    # --- reference -------------------------------------------------------------------

    def capture_reference(self, frames: Iterable[np.ndarray]) -> Tuple[bool, str]:
        """Take the reference from several frames of the empty table (their median)."""
        labs, tds = [], []
        for f in frames:
            table, robots = self.markers(f)
            res = self.tracker.update(table)
            if not res.healthy:
                return False, f"table pose not found ({res.markers} corner markers seen)"
            if robots:
                return False, f"robots on the table (markers {sorted(robots)}): the reference must be empty"
            if res.moved or self._maps is None:
                self._maps = topdown_maps(self.spec, self.cam, self.tracker.pose, self.p.px_per_mm)
            labs.append(self._topdown_lab(f))
            tds.append(self.last_topdown)
        if not labs:
            return False, "no frames"
        self.reference = np.median(np.stack(labs), 0).astype(np.float32)
        self.reference_bgr = np.median(np.stack(tds), 0).astype(np.uint8)
        self.filter.reset()
        return True, f"reference taken from {len(labs)} frames"

    def refresh_reference(self, frame) -> Tuple[bool, str]:
        """Replace the reference, only if the table is still empty apart from lighting."""
        if self.reference is None:
            return False, "no reference yet: use capture_reference"
        table, robots = self.markers(frame)
        res = self.tracker.update(table)
        if not res.healthy:
            return False, "table pose not found"
        if robots:
            return False, f"robots on the table (markers {sorted(robots)})"
        if self.last_obs is not None and (self.last_obs == MOVING).any():
            return False, "something is moving on the table"
        lab = self._topdown_lab(frame)
        g = self._gain(lab, self.reference, np.ones(lab.shape[:2], bool))
        cur = lab.copy()
        cur[..., 0] /= g
        frac = self._cell_fraction(self._lab_distance(cur, self.reference) > self.p.diff_thresh)
        busy = int((frac > self.p.clear_frac).sum())
        if busy:
            return False, f"table not empty: {busy} cells differ from the reference"
        self.reference = lab
        self.reference_bgr = self.last_topdown.copy()
        return True, f"reference refreshed (brightness ×{g:.2f})"

    # --- the frame -------------------------------------------------------------------

    def process(self, frame: np.ndarray, t: float) -> Snapshot:
        s, p = self.spec, self.p
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        self.frame_no += 1
        table, robot_px = self.markers(frame)
        timings["markers"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        res = self.tracker.update(table)
        timings["pose"] = time.perf_counter() - t1
        unknown = np.full((s.rows, s.cols), UNKNOWN, np.uint8)
        if not res.healthy:
            self.filter.reset()
            self._prev_lab = None
            return Snapshot(t, self.frame_no, unknown, healthy=False, timings=timings,
                            note=f"table pose lost ({res.markers} of 4 corner markers)")
        if res.moved or self._maps is None:
            self._maps = topdown_maps(s, self.cam, self.tracker.pose, p.px_per_mm)
            self._prev_lab = None
        if self.reference is None:
            return Snapshot(t, self.frame_no, unknown, healthy=False, timings=timings,
                            note="no reference photo of the empty table yet")

        # robots, parallax-corrected
        t1 = time.perf_counter()
        robots: Dict[int, RobotSeen] = {}
        for mid, c in robot_px.items():
            xy = pixels_to_plane(self.cam, self.tracker.pose, c, s.robot_height_mm).mean(0)
            cell = s.cell_of(*xy)
            self._last_seen[mid] = (t, (float(xy[0]), float(xy[1])))
            if s.inside(cell):
                robots[mid] = RobotSeen(cell, (float(xy[0]), float(xy[1])))
        lost = [m for m, (ts, _) in self._last_seen.items()
                if m not in robot_px and t - ts <= p.lost_window_s]
        timings["robots"] = time.perf_counter() - t1

        # top-down comparison with the empty table, and with the previous frame
        t1 = time.perf_counter()
        lab = self._topdown_lab(frame)
        timings["rectify"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        centres = [r.xy_mm for r in robots.values()] + [self._last_seen[m][1] for m in lost]
        rmask = self._robot_mask(centres)
        g = self._gain(lab, self.reference, ~rmask)
        lab[..., 0] /= g
        diff = (self._lab_distance(lab, self.reference) > p.diff_thresh) & ~rmask
        diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, self._kernel).astype(bool)
        frac = self._cell_fraction(diff)
        moving = np.zeros_like(frac, bool)
        if self._prev_lab is not None:
            excl = rmask | (self._prev_mask if self._prev_mask is not None else False)
            mot = (self._lab_distance(lab, self._prev_lab) > p.motion_thresh) & ~excl
            mot = cv2.morphologyEx(mot.astype(np.uint8), cv2.MORPH_OPEN, self._kernel).astype(bool)
            moving = self._cell_fraction(mot) > p.motion_frac
        self._prev_lab, self._prev_mask = lab, rmask
        # no middle ground: a sliver of an obstacle in a cell still blocks it
        obs = np.where(frac < p.clear_frac, CLEAR, OCCUPIED).astype(np.uint8)
        obs[moving] = MOVING
        self.last_obs = obs
        states = self.filter.update(obs)
        for m in lost:
            cx, cy = s.cell_of(*self._last_seen[m][1])
            states[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = UNKNOWN
        states = inflate(states, p.inflate_cells)
        timings["cells"] = time.perf_counter() - t1
        timings["total"] = time.perf_counter() - t0
        note = f"brightness ×{g:.2f}" if abs(g - 1) > 0.05 else ""
        return Snapshot(t, self.frame_no, states, robots=robots, lost_robots=sorted(lost), healthy=True,
                        timings=timings, note=note)
