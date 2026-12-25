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

Switchable options (`DetectParams`, all off by default, so the steps above are the
reference behaviour), for what the realism effects in perception/synth.py exposed:
- `lighting="local"`: a smooth brightness field per region instead of one gain
  per frame, for light that changes unevenly (a lamp, a window, a passing cloud).
- `robot_shadows`: estimate where the light is from the shadows next to the
  robots. What looks like a robot's own shadow then doesn't block a cell, but it
  doesn't clear one either: something grey could stand in it. The cell keeps the
  state it had, unless the learned model can tell. Cells that were blocked before
  the robot came stay blocked.
- `edges`: a cell with new edges that the empty table didn't have counts as
  occupied, which catches objects close in colour to the table.
- `marker_retry`: a marker (robot or corner) missed in the full frame is looked
  for again, enlarged 2× with a finer detector, around where it was last seen.
- `learned`: ask the trained floor model too (learn/), and combine both views by the
  rule in learn/combine.py. Needs a model (`set_model`); without one nothing changes.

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

from .cells import AMBIGUOUS, CLEAR, MOVING, OCCUPIED, CellFilter, FilterParams, inflate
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
    lighting: str = "global"          # "global": one brightness gain per frame; "local": a smooth field
    light_block_px: int = 64          # local lighting: block size for the brightness field (mm at 1 px/mm)
    robot_shadows: bool = False       # mask each robot's shadow, with the light direction estimated live
    edges: bool = False               # new edges in a cell count as an obstacle
    edge_thresh: float = 40.0         # Sobel magnitude above the reference's for a "new edge" pixel
    edge_frac: float = 0.02           # share of a cell's pixels on new edges that makes it occupied
    edge_spread_px: int = 4           # an edge this close to a cell boundary counts for both cells
    marker_retry: bool = False        # look again, enlarged, for markers that just went missing
    learned: bool = False             # combine with the learned floor model (learn/combine.py)


class Perception:
    def __init__(self, spec: TableSpec, cam: CameraModel, params: DetectParams = DetectParams(),
                 filt: FilterParams = FilterParams()):
        self.spec, self.cam, self.p = spec, cam, params
        self.tracker = TableTracker(spec, cam)
        dp = cv2.aruco.DetectorParameters()
        dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(aruco_dictionary(), dp)
        fine = cv2.aruco.DetectorParameters()               # for marker_retry, on a 2× enlarged window
        fine.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        fine.adaptiveThreshWinSizeMin, fine.adaptiveThreshWinSizeMax, fine.adaptiveThreshWinSizeStep = 3, 33, 4
        fine.minMarkerPerimeterRate = 0.02
        fine.polygonalApproxAccuracyRate = 0.06
        fine.perspectiveRemovePixelPerCell = 8
        fine.maxErroneousBitsInBorderRate = 0.5
        fine.errorCorrectionRate = 0.8
        self.detector_fine = cv2.aruco.ArucoDetector(aruco_dictionary(), fine)
        self._last_px: Dict[int, np.ndarray] = {}           # last image position of each robot marker
        self.shadow_offset: Optional[np.ndarray] = None     # estimated robot-shadow offset (mm), or None
        self._shadow_votes = 0
        self._shapes = None                                 # see _shadow_shapes
        self._alone = np.zeros((spec.rows, spec.cols), bool)    # cells that got blocked with no robot near
        self.retried = 0                                    # markers found by marker_retry
        self._ref_grad: Optional[np.ndarray] = None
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
        self.model = None                                   # learn.model.FloorModel, see set_model
        self.shadow_model = None                            # a candidate that only watches (learn/improve.py)
        self.normal_table = None                            # learn.anomaly.EmptyTable, from the reference frames
        self.keep_features = False                          # compute tile features even without a model
        self.guarded_cells: Iterable[Tuple[int, int]] = ()  # cells beside robots: the model may not free these
        self.last_features: Optional[np.ndarray] = None     # tile features of the last frame
        self.last_occupied: Optional[np.ndarray] = None     # what the classical comparison alone blocks
        self.last_normal: Optional[np.ndarray] = None       # cells that pass the empty-table check
        self.last_robot_mask: Optional[np.ndarray] = None
        self.last_scores: Dict[str, np.ndarray] = {}        # the model's view of the last frame, per cell
        self._ref_gray: Optional[np.ndarray] = None
        k = np.ones((3, 3), np.uint8)
        self._kernel = k

    # --- the learned model ----------------------------------------------------------------

    def set_model(self, model) -> None:
        """Use a trained floor model (or None for none) from the next frame on."""
        self.model = model
        self.last_scores = {}

    def forget_motion(self) -> None:
        """Don't compare the next frame with the last one."""
        self._prev_lab = None

    def _wants_features(self) -> bool:
        return self.keep_features or (self.p.learned and self.model is not None) or self.shadow_model is not None

    def _features(self, lab, topdown_bgr, gain) -> np.ndarray:
        from learn.features import tile_features
        if self._ref_gray is None:
            self._ref_gray = cv2.cvtColor(self.reference_bgr, cv2.COLOR_BGR2GRAY)
        return tile_features(lab, self.reference, cv2.cvtColor(topdown_bgr, cv2.COLOR_BGR2GRAY), self._ref_gray, gain,
                             self.spec.rows, self.spec.cols)

    def _learn_normal(self, topdowns) -> None:
        """Remember what the empty table looks like in every light it may get (learn/anomaly.py)."""
        from learn.anomaly import EmptyTable, cast_shadows
        rng = np.random.default_rng(0)
        feats = []
        for i in range(24):
            td = topdowns[i % len(topdowns)]
            light = 1.0 if i < 4 else float(rng.uniform(0.7, 1.1))
            dark = td if i < 4 else cast_shadows(td, rng, light)
            lab = self._lab(dark)
            gain = light if i % 2 else 1.0                  # light the pipeline has, or hasn't, evened out
            lab[..., 0] /= gain
            feats.append(self._features(lab, dark, gain))
        self.normal_table = EmptyTable.fit(np.stack(feats))

    def _ask_model(self, obs, lab, gain, rmask, lost) -> np.ndarray:
        from learn.combine import combine
        from learn.features import to_cells, with_oddness
        from learn.model import cell_scores
        s = self.spec
        f = self._features(lab, self.last_topdown, gain)
        if self.normal_table is None:
            self._learn_normal([self.reference_bgr])
        covered = cv2.resize(rmask.astype(np.float32), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_AREA) > 0.02
        odd = np.where(covered, 0, self.normal_table.score(f))
        f = self.last_features = with_oddness(f, odd)
        f[covered] = 0                                      # under a robot: nothing to judge
        self.last_normal = to_cells(odd, s.rows, s.cols).max(-1) <= 1
        self.last_scores = {}
        if self.shadow_model is not None:
            b, c = cell_scores(self.shadow_model, f, s.rows, s.cols)
            self.last_scores.update(shadow_block=b, shadow_clear=c)
        if not (self.p.learned and self.model is not None):
            return obs
        block, clear = cell_scores(self.model, f, s.rows, s.cols)
        near = lambda cells: self._around(cells)
        out, cleared, added = combine(obs, block, clear, self.last_normal, self.model, self.filter.state == FREE,
                                      near(self.guarded_cells), near([s.cell_of(*self._last_seen[m][1]) for m in lost]))
        self.last_scores.update(block=block, clear=clear, cleared=cleared, added=added)
        return out

    def _around(self, cells) -> np.ndarray:
        out = np.zeros((self.spec.rows, self.spec.cols), bool)
        for x, y in cells:
            out[max(y - 1, 0):max(y + 2, 0), max(x - 1, 0):max(x + 2, 0)] = True
        return out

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

    def _retry_marker(self, gray, mid: int, centre_px) -> Optional[np.ndarray]:
        h, w = gray.shape
        cx, cy = int(centre_px[0]), int(centre_px[1])
        x0, y0, x1, y1 = max(cx - 70, 0), max(cy - 70, 0), min(cx + 70, w), min(cy + 70, h)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        win = cv2.resize(gray[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = self.detector_fine.detectMarkers(win)
        if ids is None:
            return None
        for c, i in zip(corners, ids.ravel()):
            if int(i) == mid:
                return c.reshape(4, 2) / 2 + [x0, y0]
        return None

    def _gain_field(self, lab: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Brightness ratio to the reference, smooth over the table (lighting="local").

        Per block, the median ratio over pixels whose colour (a, b) still matches the
        reference; then a 3 × 3 median over blocks, so a block taken up by an object
        is outvoted by its neighbours; then a smooth upscale."""
        p, ref = self.p, self.reference
        L, Lr = lab[..., 0], ref[..., 0]
        chroma = np.hypot(lab[..., 1] - ref[..., 1], lab[..., 2] - ref[..., 2])
        use = valid & (Lr > 20) & (chroma < p.diff_thresh / 2)
        ratio = np.where(use, L / np.maximum(Lr, 1.0), np.nan).astype(np.float32)
        B, step = p.light_block_px, 4                     # every 4th pixel each way: same medians, 16× less work
        h, w = L.shape
        gh, gw = -(-h // B), -(-w // B)
        pad = np.full((gh * B, gw * B), np.nan, np.float32)
        pad[:h, :w] = ratio
        b = B // step
        sub = pad[::step, ::step]
        blocks = sub.reshape(gh, b, gw, b).transpose(0, 2, 1, 3).reshape(gh, gw, b * b)
        enough = np.isfinite(blocks).sum(-1) >= 0.25 * b * b
        with np.errstate(all="ignore"):
            med = np.where(enough, np.nanmedian(np.where(enough[..., None], blocks, 0), -1), np.nan)
        overall = np.nanmedian(med) if np.isfinite(med).any() else 1.0
        med = np.where(np.isfinite(med), med, overall)
        padded = np.pad(med, 1, mode="edge")
        stack = np.stack([padded[dy:dy + gh, dx:dx + gw] for dy in range(3) for dx in range(3)])
        med = np.median(stack, 0).astype(np.float32)
        # smooth it at 1/8 resolution (a full-size blur this wide costs more than everything else)
        small = cv2.resize(med, (gw * B // 8, gh * B // 8), interpolation=cv2.INTER_LINEAR)
        small = cv2.GaussianBlur(small, (0, 0), B / 16)
        field = cv2.resize(small, (gw * B, gh * B), interpolation=cv2.INTER_LINEAR)[:h, :w]
        return np.clip(field, 0.5, 1.6)

    def _estimate_shadow(self, lab: np.ndarray, rmask: np.ndarray, centres) -> None:
        """Where robot shadows fall, as one offset for all robots (the light is far away).

        Every robot has the same size and height, so for a given light the shape of its
        shadow is known: its base swept along the offset. Of a fan of offsets, take the
        one whose shape best matches the pixels around all robots that got darker without
        changing colour. Averaged over frames, so a neighbouring box can't swing it."""
        p, ref = self.p, self.reference
        shade = (lab[..., 0] < 0.92 * ref[..., 0]) & (lab[..., 0] > 0.3 * ref[..., 0]) \
            & (np.hypot(lab[..., 1] - ref[..., 1], lab[..., 2] - ref[..., 2]) < 10)
        offsets, shapes = self._shadow_shapes()
        step, half = self.SHADOW_STEP_MM, self.SHADOW_HALF_MM
        g = np.arange(-half + step / 2, half, step)
        gx, gy = np.meshgrid(g, g)
        h, w = shade.shape
        # +1 for a shaded pixel, -1 for a lit one, 0 where a robot is, the table ends, or something
        # stood before any robot came: that isn't a robot's shadow
        known = cv2.resize(self._alone.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        value = np.where(rmask | known, 0.0, np.where(shade, 1.0, -1.0)).astype(np.float32)
        total, size = np.zeros(len(offsets), np.float32), np.zeros(len(offsets), np.float32)
        for x, y in centres:
            px, py = ((x + gx) * p.px_per_mm).astype(int), ((y + gy) * p.px_per_mm).astype(int)
            inside = (px >= 0) & (py >= 0) & (px < w) & (py < h)
            v = np.where(inside, value[np.clip(py, 0, h - 1), np.clip(px, 0, w - 1)], 0.0).ravel().astype(np.float32)
            total += shapes @ v
            size += shapes @ (v != 0).astype(np.float32)
        best = int(np.argmax(total))
        if size[best] < 10 or total[best] < 0.4 * size[best]:
            return                                          # no clear shadow
        v = offsets[best]
        self.shadow_offset = v if self.shadow_offset is None else 0.8 * self.shadow_offset + 0.2 * v
        self._shadow_votes += 1

    SHADOW_STEP_MM, SHADOW_HALF_MM = 4.0, 140.0

    def _shadow_shapes(self):
        """(offsets in mm, for each the shadow shape around a robot as a flat 0/1 grid). Computed once."""
        if self._shapes is None:
            step, half = self.SHADOW_STEP_MM, self.SHADOW_HALF_MM
            n = int(round(2 * half / step))
            r = self.spec.robot_radius_mm
            ang = np.linspace(0, 2 * np.pi, 20, endpoint=False)
            circle = np.stack([np.cos(ang), np.sin(ang)], 1) * r
            offsets, shapes = [], []
            for a in np.radians(np.arange(0, 360, 7.5)):
                for d in np.arange(10, 2.2 * self.spec.robot_height_mm + 1, 5):
                    off = d * np.array([np.cos(a), np.sin(a)])
                    m = np.zeros((n, n), np.uint8)
                    q = cv2.convexHull(np.round((np.concatenate([circle, circle + off]) + half) / step - 0.5).astype(np.int32))
                    cv2.fillConvexPoly(m, q, 1)
                    offsets.append(off)
                    shapes.append(m.ravel())
            self._shapes = np.array(offsets), np.array(shapes, np.float32)
        return self._shapes

    def _new_edges(self, td_gray: np.ndarray, gain) -> np.ndarray:
        """Pixels on strong edges that the empty table doesn't have."""
        def grad(g):
            g = cv2.GaussianBlur(g, (3, 3), 0)
            return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        if self._ref_grad is None:
            self._ref_grad = grad(cv2.cvtColor(self.reference_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32))
        cur = td_gray.astype(np.float32) / gain
        return (grad(cur) - self._ref_grad) > self.p.edge_thresh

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
        self._ref_grad = self._ref_gray = self.normal_table = None
        self.filter.reset()

    def _robot_mask(self, centres: Iterable[Tuple[float, float]], with_shadows: bool = True) -> np.ndarray:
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
        shadow = self.shadow_offset if (p.robot_shadows and self._shadow_votes >= 5) else None
        for (x, y) in centres:
            top = np.array([C[0] + (x - C[0]) * f, C[1] + (y - C[1]) * f])
            pts = np.concatenate([np.array([x, y]) + circle * r, top + circle * r * f])
            hull = cv2.convexHull((pts * k).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
            if shadow is not None and with_shadows:
                rs = r + 6                                 # the shadow's soft edge
                pts = np.concatenate([np.array([x, y]) + circle * rs, np.array([x, y]) + shadow + circle * rs])
                cv2.fillConvexPoly(mask, cv2.convexHull((pts * k).astype(np.int32)), 1)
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
            if self._wrong_size(f):
                return False, self._wrong_size(f)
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
        self._ref_grad = self._ref_gray = self.normal_table = None
        if self._wants_features():
            self._learn_normal(tds[:4])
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
        self._ref_grad = self._ref_gray = self.normal_table = None
        return True, f"reference refreshed (brightness ×{g:.2f})"

    def _wrong_size(self, frame) -> str:
        """A lens calibration only holds for the picture size it was made with."""
        h, w = frame.shape[:2]
        return "" if (w, h) == tuple(self.cam.size) else \
            f"the picture is {w}×{h}, but the calibration is for {self.cam.size[0]}×{self.cam.size[1]}"

    # --- the frame -------------------------------------------------------------------

    def process(self, frame: np.ndarray, t: float) -> Snapshot:
        s, p = self.spec, self.p
        self.last_features, self.last_scores = None, {}     # nothing about this frame is known yet
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        self.frame_no += 1
        wrong = self._wrong_size(frame)
        if wrong:
            return Snapshot(t, self.frame_no, np.full((s.rows, s.cols), UNKNOWN, np.uint8), healthy=False, note=wrong)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        table, robot_px = self.markers(gray)
        if p.marker_retry:                                  # corner markers too: two missing stop everything
            for mid in self.spec.corner_ids:
                if mid not in table and mid in self._last_px:
                    c = self._retry_marker(gray, mid, self._last_px[mid])
                    if c is not None:
                        table[mid] = c
                        self.retried += 1
            for mid, c in table.items():
                self._last_px[mid] = c.mean(0)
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
        if p.marker_retry:
            for mid, (ts, _) in list(self._last_seen.items()):
                if mid not in robot_px and t - ts <= p.lost_window_s and mid in self._last_px:
                    c = self._retry_marker(gray, mid, self._last_px[mid])
                    if c is not None:
                        robot_px[mid] = c
                        self.retried += 1
        robots: Dict[int, RobotSeen] = {}
        for mid, c in robot_px.items():
            self._last_px[mid] = c.mean(0)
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
        body = rmask = self._robot_mask(centres, with_shadows=False)
        if p.lighting == "local":
            gain = self._gain_field(lab, ~self._robot_mask(centres))
            g = float(np.median(gain))
        else:
            g = gain = self._gain(lab, self.reference, ~rmask)
        lab[..., 0] /= gain
        if p.robot_shadows and centres:
            if robots:
                self._estimate_shadow(lab, body, [r.xy_mm for r in robots.values()])
            rmask = self._robot_mask(centres)               # bodies and where their shadows should be
        diff = (self._lab_distance(lab, self.reference) > p.diff_thresh) & ~body
        diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, self._kernel).astype(bool)
        frac = self._cell_fraction(diff)
        # Darker without a change of colour, where a robot's shadow should be: may be just that.
        shade = rmask & (lab[..., 0] < self.reference[..., 0]) & (
            np.hypot(lab[..., 1] - self.reference[..., 1], lab[..., 2] - self.reference[..., 2]) < 10)
        sure = self._cell_fraction(diff & ~shade)
        if p.edges:
            td_gray = cv2.cvtColor(self.last_topdown, cv2.COLOR_BGR2GRAY)
            found = self._new_edges(td_gray, gain)
            # a robot's shadow has edges of its own: near it, they prove nothing either way
            for mask, name in ((body, "all"), (rmask, "sure")):
                edges = found & ~cv2.dilate(mask.astype(np.uint8), self._kernel, iterations=3).astype(bool)
                # an edge on or near a cell boundary counts for the cells on both sides
                if p.edge_spread_px:
                    n = 2 * p.edge_spread_px + 1
                    edges = cv2.dilate(edges.astype(np.uint8), np.ones((n, n), np.uint8)).astype(bool)
                hit = np.where(self._cell_fraction(edges) >= p.edge_frac, 1.0, 0.0)
                if name == "all":
                    frac = np.maximum(frac, hit)
                else:
                    sure = np.maximum(sure, hit)
        moving = np.zeros_like(frac, bool)
        if self._prev_lab is not None:
            excl = rmask | (self._prev_mask if self._prev_mask is not None else False)
            mot = (self._lab_distance(lab, self._prev_lab) > p.motion_thresh) & ~excl
            mot = cv2.morphologyEx(mot.astype(np.uint8), cv2.MORPH_OPEN, self._kernel).astype(bool)
            moving = self._cell_fraction(mot) > p.motion_frac
        self._prev_lab, self._prev_mask = lab, rmask
        # no middle ground: a sliver of an obstacle in a cell still blocks it
        obs = np.where(frac < p.clear_frac, CLEAR, OCCUPIED).astype(np.uint8)
        self.last_occupied, self.last_robot_mask = obs == OCCUPIED, body
        obs[(obs == OCCUPIED) & (sure < p.clear_frac) & ~self._alone] = AMBIGUOUS
        obs[moving] = MOVING
        if self._wants_features():
            t2 = time.perf_counter()
            obs = self._ask_model(obs, lab, gain, body, lost)
            timings["model"] = time.perf_counter() - t2
        self.last_obs = obs
        states = self.filter.update(obs)
        near = self._around([s.cell_of(*c) for c in centres])
        near |= self._around([c for c in zip(*np.nonzero(near)[::-1])]) if centres else near    # a shadow can reach two cells
        self._alone = (states == BLOCKED) & (self._alone | ~near)
        for m in lost:
            cx, cy = s.cell_of(*self._last_seen[m][1])
            states[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = UNKNOWN
        states = inflate(states, p.inflate_cells)
        timings["cells"] = time.perf_counter() - t1
        timings["total"] = time.perf_counter() - t0
        note = f"brightness ×{g:.2f}" if abs(g - 1) > 0.05 else ""
        return Snapshot(t, self.frame_no, states, robots=robots, lost_robots=sorted(lost), healthy=True,
                        seen_now=obs != CLEAR, timings=timings, note=note)
