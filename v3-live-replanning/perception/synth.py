"""A small ray-caster that renders test frames of the tabletop rig.

There is no camera yet, so perception is tested against frames rendered here,
where the truth is known exactly: where every box, robot and hand is, through a
real lens model (distortion included) and a tilted camera, with noise and
lighting changes. It is a test fixture, not a claim about real footage: real
clips are recorded in M5 and replace these as regression tests.

Geometry: the table is the plane z = 0, boxes are upright cuboids, robots are
cylinders with an ArUco marker on top, a hand is an ellipsoid. Each pixel's ray
is intersected with every object near it; the nearest hit wins.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .rig import CameraModel, Pose, TableSpec, aruco_dictionary, project

TEX_PX_PER_MM = 2.0


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    height: float = 40.0
    colour: Tuple[int, int, int] = (60, 95, 150)          # BGR: brown cardboard


@dataclass
class Robot:
    marker_id: int
    x: float
    y: float
    heading_deg: float = 0.0


@dataclass
class Hand:
    x: float
    y: float
    height: float = 110.0                                  # centre height above the table
    radii: Tuple[float, float, float] = (45.0, 60.0, 22.0)


@dataclass
class Scene:
    boxes: List[Box] = field(default_factory=list)
    robots: List[Robot] = field(default_factory=list)
    hands: List[Hand] = field(default_factory=list)
    gain: float = 1.0                                      # global brightness (lighting drift)
    cover_corners: Sequence[int] = ()                      # corner marker ids hidden (e.g. by a sleeve)


class Renderer:
    def __init__(self, spec: TableSpec, cam: CameraModel, pose: Pose, seed: int = 0, noise: float = 2.0):
        self.spec, self.cam, self.pose = spec, cam, pose
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        w, h = cam.size
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        px = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
        n = cv2.undistortPoints(px, cam.K, cam.dist).reshape(-1, 2)
        d = (pose.R.T @ np.column_stack([n, np.ones(len(n))]).T).T
        self.dirs = d.reshape(h, w, 3)                     # ray directions in table coordinates
        self.origin = pose.centre
        self._build_table()
        self._marker_tex = {}
        self._noise_bank = []
        self._frames = 0

    # --- static table ------------------------------------------------------------

    def _build_table(self):
        s, k = self.spec, TEX_PX_PER_MM
        m = s.corner_offset_mm + s.corner_marker_mm
        self.tex_x0, self.tex_y0 = -m, -m
        tw, th = int((s.width_mm + 2 * m) * k), int((s.height_mm + 2 * m) * k)
        rng = np.random.default_rng(7)
        base = np.array([196, 204, 208], np.float32)       # light grey-beige table top
        grain = cv2.GaussianBlur(rng.normal(0, 6, (th, tw)).astype(np.float32), (0, 0), 3)
        tex = np.clip(base[None, None, :] + grain[..., None], 0, 255).astype(np.uint8)
        # faint grid lines, as a printed mat might have
        for c in range(s.cols + 1):
            x = int((c * s.cell_mm - self.tex_x0) * k)
            cv2.line(tex, (x, int(-self.tex_y0 * k)), (x, int((s.height_mm - self.tex_y0) * k)), (180, 186, 190), 1)
        for r in range(s.rows + 1):
            y = int((r * s.cell_mm - self.tex_y0) * k)
            cv2.line(tex, (int(-self.tex_x0 * k), y), (int((s.width_mm - self.tex_x0) * k), y), (180, 186, 190), 1)
        d = aruco_dictionary()
        size = int(s.corner_marker_mm * k)
        for mid, (cx, cy) in s.corner_centres().items():
            img = cv2.aruco.generateImageMarker(d, mid, size)
            x0 = int(round((cx - s.corner_marker_mm / 2 - self.tex_x0) * k))
            y0 = int(round((cy - s.corner_marker_mm / 2 - self.tex_y0) * k))
            q = int(6 * k)                                  # white quiet zone around the marker
            cv2.rectangle(tex, (x0 - q, y0 - q), (x0 + size + q, y0 + size + q), (250, 250, 250), -1)
            tex[y0:y0 + size, x0:x0 + size] = img[..., None]
        self.table_tex = tex

        # where every pixel's ray meets the table, as texture coordinates
        t = -self.origin[2] / self.dirs[..., 2]
        X = self.origin[0] + self.dirs[..., 0] * t
        Y = self.origin[1] + self.dirs[..., 1] * t
        mx = ((X - self.tex_x0) * k).astype(np.float32)
        my = ((Y - self.tex_y0) * k).astype(np.float32)
        floor = (40, 44, 48)                                # dark floor beyond the table
        self.base = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=floor)
        self.t_table = t
        self.table_xy = (X, Y)

    def _robot_top(self, marker_id: int) -> np.ndarray:
        if marker_id not in self._marker_tex:
            s, k = self.spec, TEX_PX_PER_MM
            r = int(s.robot_radius_mm * k)
            top = np.full((2 * r, 2 * r, 3), 235, np.uint8)
            size = int(s.robot_marker_mm * k)
            img = cv2.aruco.generateImageMarker(aruco_dictionary(), marker_id, size)
            o = r - size // 2
            top[o:o + size, o:o + size] = img[..., None]
            self._marker_tex[marker_id] = top
        return self._marker_tex[marker_id]

    # --- objects ---------------------------------------------------------------------

    def _window(self, corners3d, pad=4):
        p = project(self.cam, self.pose, corners3d)
        w, h = self.cam.size
        x0, y0 = np.floor(p.min(0)).astype(int) - pad
        x1, y1 = np.ceil(p.max(0)).astype(int) + pad
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x0 >= x1 or y0 >= y1:
            return None
        return slice(y0, y1), slice(x0, x1)

    def _box(self, b: Box, img, depth):
        corners = [[x, y, z] for x in (b.x0, b.x1) for y in (b.y0, b.y1) for z in (0, -b.height)]
        win = self._window(corners)
        if win is None:
            return
        d = self.dirs[win]
        o = self.origin
        lo = np.array([b.x0, b.y0, -b.height])
        hi = np.array([b.x1, b.y1, 0.0])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d
            t2 = (hi - o) / d
        tmin = np.minimum(t1, t2)
        tmax = np.maximum(t1, t2)
        t_near = tmin.max(-1)
        face = tmin.argmax(-1)                              # 0: x side, 1: y side, 2: top
        hit = (t_near <= tmax.min(-1)) & (t_near > 0) & (t_near < depth[win])
        shade = np.array([0.78, 0.66, 1.0])[face]
        col = (np.array(b.colour, np.float32)[None, None, :] * shade[..., None]).astype(np.uint8)
        img[win][hit] = col[hit]
        depth[win][hit] = t_near[hit]

    def _robot(self, r: Robot, img, depth):
        s = self.spec
        R, H = s.robot_radius_mm, s.robot_height_mm
        corners = [[r.x + dx, r.y + dy, z] for dx in (-R, R) for dy in (-R, R) for z in (0, -H)]
        win = self._window(corners)
        if win is None:
            return
        d = self.dirs[win]
        o = self.origin
        # top disc at z = -H
        tt = (-H - o[2]) / d[..., 2]
        xt = o[0] + d[..., 0] * tt - r.x
        yt = o[1] + d[..., 1] * tt - r.y
        on_top = (xt ** 2 + yt ** 2 <= R * R) & (tt > 0)
        # side: (ox + t dx - x)^2 + (oy + t dy - y)^2 = R^2
        ox, oy = o[0] - r.x, o[1] - r.y
        a = d[..., 0] ** 2 + d[..., 1] ** 2
        bq = 2 * (ox * d[..., 0] + oy * d[..., 1])
        c = ox * ox + oy * oy - R * R
        disc = bq * bq - 4 * a * c
        ts = (-bq - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        zs = o[2] + d[..., 2] * ts
        on_side = (disc >= 0) & (zs >= -H) & (zs <= 0) & (ts > 0)
        t_hit = np.where(on_top, tt, np.where(on_side, ts, np.inf))
        hit = np.isfinite(t_hit) & (t_hit < depth[win])
        out = img[win].copy()
        # marker texture on the top, rotated with the robot's heading
        th = np.radians(r.heading_deg)
        u = np.cos(th) * xt + np.sin(th) * yt
        v = -np.sin(th) * xt + np.cos(th) * yt
        top = self._robot_top(r.marker_id)
        k = TEX_PX_PER_MM
        mx = ((u + R) * k).astype(np.float32)
        my = ((v + R) * k).astype(np.float32)
        top_px = cv2.remap(top, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        side_col = np.array([70, 70, 74], np.uint8)
        top_hit = hit & on_top
        side_hit = hit & ~on_top
        out[top_hit] = top_px[top_hit]
        out[side_hit] = side_col
        img[win] = out
        depth[win][hit] = t_hit[hit]

    def _hand(self, h: Hand, img, depth):
        rx, ry, rz = h.radii
        cz = -h.height
        corners = [[h.x + dx, h.y + dy, cz + dz] for dx in (-rx, rx) for dy in (-ry, ry) for dz in (-rz, rz)]
        win = self._window(corners)
        if win is None:
            return
        d = self.dirs[win] / np.array([rx, ry, rz])
        o = (self.origin - np.array([h.x, h.y, cz])) / np.array([rx, ry, rz])
        a = (d * d).sum(-1)
        b = 2 * (d * o).sum(-1)
        c = (o * o).sum() - 1
        disc = b * b - 4 * a * c
        t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        hit = (disc >= 0) & (t > 0) & (t < depth[win])
        # simple shading by the surface normal's z
        p = o + d * t[..., None]
        shade = np.clip(0.55 + 0.45 * np.abs(p[..., 2]), 0, 1)
        col = (np.array([120, 150, 205], np.float32)[None, None, :] * shade[..., None]).astype(np.uint8)
        img[win][hit] = col[hit]
        depth[win][hit] = t[hit]

    def _cover(self, marker_id: int, img, depth):
        """A dark sleeve over a corner marker, a few centimetres above the table."""
        s = self.spec
        cx, cy = s.corner_centres()[marker_id]
        m = s.corner_marker_mm
        self._box(Box(cx - m, cy - m, cx + m, cy + m, height=30, colour=(50, 50, 55)), img, depth)

    # --- frames --------------------------------------------------------------------

    def render(self, scene: Scene) -> np.ndarray:
        img = self.base.copy()
        depth = self.t_table.copy()
        for b in scene.boxes:
            self._box(b, img, depth)
        for r in scene.robots:
            self._robot(r, img, depth)
        for mid in scene.cover_corners:
            self._cover(mid, img, depth)
        for h in scene.hands:
            self._hand(h, img, depth)
        out = cv2.convertScaleAbs(img, alpha=scene.gain)
        if self.noise:
            # sensor noise from a small bank of precomputed frames: drawing fresh noise
            # for every pixel costs four times as much as the rest of the frame
            if not self._noise_bank:
                for _ in range(8):
                    n = np.round(self.rng.normal(0, self.noise, out.shape)).clip(-255, 255)
                    self._noise_bank.append((n.clip(0, None).astype(np.uint8), (-n).clip(0, None).astype(np.uint8)))
            pos, neg = self._noise_bank[self._frames % len(self._noise_bank)]
            out = cv2.subtract(cv2.add(out, pos), neg)
        self._frames += 1
        return cv2.GaussianBlur(out, (3, 3), 0.6)


def default_rig(size=(1280, 720)):
    """The rig the tests use: 12 × 8 grid of 50 mm cells, camera 780 mm up, slightly tilted and off-centre."""
    spec = TableSpec()
    cam = CameraModel.typical_webcam(size)
    pose = Pose.looking_down((spec.width_mm / 2 + 25, spec.height_mm / 2 - 15), 780, tilt_deg=(1, -5), yaw_deg=2)
    return spec, cam, pose


def render_board(cam: CameraModel, pose_board: Pose, board_img: np.ndarray, board_mm: Tuple[float, float],
                 rng: Optional[np.random.Generator] = None, noise: float = 1.5) -> np.ndarray:
    """Render a flat printed board (e.g. ChArUco) seen by `cam` at `pose_board` (board → camera)."""
    w, h = cam.size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    n = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 2)
    d = (pose_board.R.T @ np.column_stack([n, np.ones(len(n))]).T).T
    o = pose_board.centre
    t = -o[2] / d[:, 2]
    X = (o[0] + d[:, 0] * t).reshape(h, w)
    Y = (o[1] + d[:, 1] * t).reshape(h, w)
    bh, bw = board_img.shape[:2]
    mx = (X / board_mm[0] * bw).astype(np.float32)
    my = (Y / board_mm[1] * bh).astype(np.float32)
    img = cv2.remap(board_img, mx, my, cv2.INTER_AREA if False else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=110)
    img = img.astype(np.float32)
    if noise:
        img += (rng or np.random.default_rng(0)).normal(0, noise, img.shape)
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.6)
