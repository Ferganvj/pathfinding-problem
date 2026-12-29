"""Draw the virtual robots into the recorded video, on the real floor and behind real things.

Everything on the floor (known cells, routes, goals, shadows) is painted on a flat sheet
seen from above, which is then laid on the floor with the phone's position for that
picture. The robots are small solid shapes, drawn by casting rays, so each of their
pixels has a distance. A pixel is shown only if the phone's depth picture has nothing
nearer there: that is what hides a robot behind a chair.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from sim.draw import ROBOT_COLOURS
from world import BLOCKED, FREE

from .app import RoomApp
from .walk import WalkFrame

LAYERS = ("robots", "routes", "map", "inset", "caption")
RADIUS, HEIGHT = 0.105, 0.15                         # metres; a robot has to fit its cell
PX = 0.01                                            # metres per pixel of the floor sheet
REACH = 5.5                                          # metres around the phone that the sheet covers
GREEN, AMBER = (64, 200, 170), (240, 165, 50)
LIGHT = np.array([0.35, 0.85, 0.40]) / np.linalg.norm([0.35, 0.85, 0.40])


def rgb(i: int) -> Tuple[int, int, int]:
    c = ROBOT_COLOURS[i % 8].lstrip("#")
    return tuple(int(c[k:k + 2], 16) for k in (0, 2, 4))


def turn_upright(R: np.ndarray) -> int:
    """How many quarter turns (np.rot90) bring "up" to the top of the picture."""
    up = R.T @ np.array([0.0, 1.0, 0.0])             # in camera axes: x right, y down
    if abs(up[1]) >= abs(up[0]):
        return 0 if up[1] < 0 else 2
    return 1 if up[0] > 0 else 3


def turned(K: np.ndarray, R: np.ndarray, size: Tuple[int, int], k: int):
    """The camera that would have taken the picture after `k` quarter turns."""
    w, h = size
    K, R = K.copy(), R.copy()
    for _ in range(k % 4):
        K = np.array([[K[1, 1], 0, K[1, 2]], [0, K[0, 0], w - K[0, 2]], [0, 0, 1.0]])
        R = R @ np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        w, h = h, w
    return K, R, (w, h)


def smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Overlay:
    def __init__(self, app: RoomApp, size: int = 960, layers: Iterable[str] = LAYERS):
        """`size`: the long side of the finished picture, in pixels."""
        self.app, self.size, self.layers = app, size, set(layers)
        if self.layers - set(LAYERS):
            raise ValueError(f"unknown layers {sorted(self.layers - set(LAYERS))}; there are {', '.join(LAYERS)}")
        self.turns: Optional[int] = None
        self._heading: Dict[str, float] = {}
        self._numbers = [self._number(r[1:]) for r in app.ids]

    @staticmethod
    def _number(text: str) -> np.ndarray:
        img = np.zeros((96, 96), np.uint8)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 2.0, 6)
        cv2.putText(img, text, ((96 - w) // 2, (96 + h) // 2), cv2.FONT_HERSHEY_DUPLEX, 2.0, 255, 6, cv2.LINE_AA)
        return img.astype(np.float32) / 255

    # --- one picture ------------------------------------------------------------------------

    def draw(self, f: WalkFrame) -> np.ndarray:
        """The picture with the overlay, upright, RGB."""
        if f.picture is None:
            raise ValueError("this frame has no colour picture to draw on")
        if self.turns is None:
            self.turns = turn_upright(f.R)
        ph, pw = f.picture.shape[:2]
        s = self.size / max(pw, ph)
        w, h = int(round(pw * s / 2)) * 2, int(round(ph * s / 2)) * 2
        img = np.rot90(cv2.resize(f.picture, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR),
                       self.turns).astype(np.float32)
        dh, dw = f.depth.shape
        K = np.diag([w / dw, h / dh, 1.0]) @ f.K
        K, R, (w, h) = turned(K, f.R, (w, h), self.turns)
        depth = np.rot90(f.depth, self.turns)
        known = cv2.resize((depth > 0.1).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.99
        scene = cv2.resize(np.ascontiguousarray(depth), (w, h), interpolation=cv2.INTER_LINEAR)
        scene = np.where(known, scene, np.float32(np.inf))

        m, eng = self.app.mapper, self.app.engine
        if m.floor is not None:
            u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
            rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).astype(np.float32)
            rays = rays @ R.T.astype(np.float32)
            img = self._floor(img, f, rays, scene)
            if eng is not None and "robots" in self.layers:
                self._robots(img, f, K, R, rays, scene)
        out = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
        if "inset" in self.layers and m.floor is not None:
            self._inset(out, f)
        if "caption" in self.layers:
            k = w / 720
            for col, off in (((0, 0, 0), 1), ((255, 255, 255), 0)):
                cv2.putText(out, "Real recording, virtual robots" if f.real else "Rendered scene, virtual robots",
                            (int(16 * k) + off, int(28 * k) + off), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, col, 1,
                            cv2.LINE_AA)
        return out

    # --- the floor --------------------------------------------------------------------------

    def _floor(self, img, f, rays, scene) -> np.ndarray:
        m = self.app.mapper
        g = m.slope
        fall = rays[..., 1] - np.float32(g[0]) * rays[..., 0] - np.float32(g[1]) * rays[..., 2]
        away = np.where(fall < -1e-3, np.float32(m.height_at(f.p[0], f.p[2]) - f.p[1]) / np.minimum(fall, np.float32(-1e-3)),
                        np.float32(0))
        x0, z0 = f.p[0] - REACH, f.p[2] - REACH
        cell = m.params.cell                               # start the sheet on a cell's edge
        x0 = m.origin[0] + math.floor((x0 - m.origin[0]) / cell) * cell
        z0 = m.origin[1] + math.floor((z0 - m.origin[1]) / cell) * cell
        sheet = self._sheet(f, x0, z0)
        at_x = np.float32((f.p[0] - x0) / PX - 0.5) + away * rays[..., 0] * np.float32(1 / PX)
        at_z = np.float32((f.p[2] - z0) / PX - 0.5) + away * rays[..., 2] * np.float32(1 / PX)
        on = cv2.remap(sheet, at_x, at_z, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        soft = 0.04 + 0.025 * away
        show = smooth((scene - away + 2 * soft) / soft) * smooth(REACH - 0.6 - away) * (away > 0.1)
        on *= show[..., None].astype(np.float32)
        img = img * (1 - on[..., 3:]) + on[..., :3]
        if "map" in self.layers:                           # the low part of things: what stops a robot
            with np.errstate(invalid="ignore"):
                up = np.where(np.isfinite(scene), -fall * (away - np.where(np.isfinite(scene), scene, 0)), 0)
            tall = m.params.robot_height
            a = 0.34 * smooth((up - 0.06) / 0.04) * smooth((tall - up) / 0.03) * smooth(4.0 - np.minimum(scene, 9)) \
                * (scene < 9)
            a = cv2.blur(a.astype(np.float32), (5, 5))[..., None]
            img += a * (np.array(AMBER, np.float32) - img)
        return img

    def _sheet(self, f, x0: float, z0: float) -> np.ndarray:
        """The floor from above around the phone: colour × opacity, and opacity."""
        app, m = self.app, self.app.mapper
        cell, k = m.params.cell, int(round(m.params.cell / PX))
        n = int(math.ceil(2 * REACH / cell)) + 1
        out = np.zeros((n * k, n * k, 4), np.float32)
        cx, cy = int(round((x0 - m.origin[0]) / cell)), int(round((z0 - m.origin[1]) / cell))

        if "map" in self.layers and app.snapshot is not None:
            free = np.zeros((n, n), np.float32)
            for (x, y), since in app.found_at.items():
                if 0 <= x - cx < n and 0 <= y - cy < n:
                    free[y - cy, x - cx] = 1.0 + 2.5 * max(0.0, 1 - (f.t - since) / 0.9)     # new floor lights up
            big = np.kron(free, np.ones((k, k), np.float32))
            edge = np.zeros((k, k), np.float32)
            edge[:2], edge[-2:], edge[:, :2], edge[:, -2:] = 1, 1, 1, 1
            a = np.minimum(0.85, big * (0.09 + 0.24 * np.tile(edge, (n, n))))
            out[..., :3], out[..., 3] = a[..., None] * np.array(GREEN, np.float32), a
        eng = app.engine
        if eng is None:
            return out

        spot = lambda c: ((c[0] - cx) * k, (c[1] - cy) * k)
        if "routes" in self.layers:
            for i, r in enumerate(app.ids):
                path = (eng.plan_paths or {}).get(r, [])
                rest = [(x + 0.5, y + 0.5) for x, y in (path[eng.progress[r] + 1:] if path else [])]
                pts = [spot(c) for c in [app.robot_xy(r, f.t)] + rest]
                mask = np.zeros(out.shape[:2], np.uint8)
                if len(pts) > 1:
                    cv2.polylines(mask, [np.round(np.array(pts) * 16).astype(np.int32)], False, 215, 5, cv2.LINE_AA, 4)
                gx, gy = (int(round(v)) for v in spot((eng.goals[r][0] + 0.5, eng.goals[r][1] + 0.5)))
                cv2.circle(mask, (gx, gy), 10, 235, 3, cv2.LINE_AA)
                cv2.circle(mask, (gx, gy), 3, 235, -1, cv2.LINE_AA)
                self._ink(out, mask, rgb(i))
        if "robots" in self.layers:
            for r in app.ids:                              # shadows
                x, y = spot(app.robot_xy(r, f.t))
                s, q = RADIUS / PX, int(RADIUS / PX * 1.9)
                a, b = int(round(x)) + 2, int(round(y)) + 2
                if q < a < out.shape[1] - q and q < b < out.shape[0] - q:
                    yy, xx = np.mgrid[-q:q, -q:q]
                    part = out[b - q:b + q, a - q:a + q]
                    dark = 0.55 * smooth((1.55 * s - np.hypot(xx, yy)) / (0.75 * s)).astype(np.float32)[..., None]
                    part[..., :3] *= 1 - dark
                    part[..., 3:] = part[..., 3:] * (1 - dark) + dark
        return out

    @staticmethod
    def _ink(out, mask, colour) -> None:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return
        part = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        a = (mask[part].astype(np.float32) / 255)[..., None]
        out[part] = out[part] * (1 - a) + a * np.array([*colour, 1.0], np.float32)

    # --- the robots -------------------------------------------------------------------------

    def _robots(self, img, f, K, R, rays, scene) -> None:
        app, m, eng = self.app, self.app.mapper, self.app.engine
        cell = m.params.cell
        todo = []
        for i, r in enumerate(app.ids):
            cx, cy = app.robot_xy(r, f.t)
            x, z = m.origin[0] + cx * cell, m.origin[1] + cy * cell
            base = np.array([x, m.height_at(x, z), z])
            if r in eng.moving:
                tx, ty = eng.moving[r][2]
                want = math.atan2(ty + 0.5 - cy, tx + 0.5 - cx)
                had = self._heading.get(r, want)
                self._heading[r] = had + 0.35 * ((want - had + math.pi) % (2 * math.pi) - math.pi)
            far = float((R.T @ (base - f.p))[2])
            if 0.35 < far < 9.0:
                todo.append((far, i, r, base))
        for _, i, r, base in sorted(todo, key=lambda q: -q[0]):
            self._robot(img, f.p, K, R, scene, base, self._heading.get(r, 0.0), i)

    def _robot(self, img, p, K, R, scene, base, heading, i) -> None:
        h, w = scene.shape
        box = np.array([[a * RADIUS, y, b * RADIUS] for a in (-1, 1) for b in (-1, 1) for y in (0, HEIGHT)])
        c = (box + base - p) @ R
        u, v = K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]
        u0, u1, v0, v1 = max(0, int(u.min()) - 1), min(w, int(u.max()) + 2), max(0, int(v.min()) - 1), min(h, int(v.max()) + 2)
        if u1 - u0 < 2 or v1 - v0 < 2:
            return
        n = 2                                              # samples per pixel and direction, for clean edges
        uu, vv = np.meshgrid(u0 + (np.arange((u1 - u0) * n) + 0.5) / n, v0 + (np.arange((v1 - v0) * n) + 0.5) / n)
        d = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1) @ R.T
        o = p - base
        near = np.full(uu.shape, np.inf)
        colour = np.zeros((*uu.shape, 3))
        body = np.array(rgb(i), float)

        def lit(nrm):
            return (0.74 + 0.40 * np.clip(nrm @ LIGHT, -0.3, 1))[..., None]

        def tube(rad, y0, y1, paint):
            with np.errstate(divide="ignore", invalid="ignore"):
                a = d[..., 0] ** 2 + d[..., 2] ** 2
                b = o[0] * d[..., 0] + o[2] * d[..., 2]
                disc = b * b - a * (o[0] ** 2 + o[2] ** 2 - rad * rad)
                t = (-b - np.sqrt(disc)) / a
                y = o[1] + t * d[..., 1]
            hit = (disc > 0) & (t > 0.05) & (y >= y0) & (y <= y1) & (t < near)
            x, z = o[0] + t * d[..., 0], o[2] + t * d[..., 2]
            nrm = np.stack([x, np.zeros_like(x), z], -1) / rad
            near[hit] = t[hit]
            colour[hit] = (paint(np.arctan2(z, x), y) * lit(nrm))[hit]

        def lid(rad, y, paint):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (y - o[1]) / d[..., 1]
            x, z = o[0] + t * d[..., 0], o[2] + t * d[..., 2]
            hit = (t > 0.05) & (x * x + z * z <= rad * rad) & (t < near)
            near[hit] = t[hit]
            colour[hit] = (paint(x, z) * lit(np.array([0.0, 1, 0])))[hit]

        def side(angle, y):
            off = np.abs((angle - heading + math.pi) % (2 * math.pi) - math.pi)
            out = np.broadcast_to(body, (*angle.shape, 3)).copy()
            out[(off < 0.95) & (y > 0.075) & (y < 0.115)] = (28, 32, 38)                              # visor
            out[(np.abs(off - 0.38) < 0.11) & (np.abs(y - 0.095) < 0.010)] = (235, 250, 255)          # eyes
            return out

        def top(x, z):
            out = np.broadcast_to(body * 0.55 + 255 * 0.45, (*x.shape, 3)).copy()
            rr = np.hypot(x, z)
            out[rr > 0.082] = body
            # the number reads the right way up for whoever holds the phone
            ax = R[:, 0] * [1, 0, 1]                                  # to the right in the picture
            ax = ax / max(1e-6, np.linalg.norm(ax))
            a, b = x * ax[0] + z * ax[2], -x * ax[2] + z * ax[0]       # b: towards the phone
            q = self._numbers[i]
            ink = cv2.remap(q, ((a / 0.15 + 0.5) * 95).astype(np.float32), ((b / 0.15 + 0.5) * 95).astype(np.float32),
                            cv2.INTER_LINEAR, borderValue=0)[..., None]
            return out * (1 - ink) + ink * np.array([30.0, 34, 40])

        tube(RADIUS * 0.9, 0.0, 0.028, lambda a, y: np.full((*a.shape, 3), 40.0))
        tube(RADIUS, 0.028, HEIGHT, side)
        lid(RADIUS, HEIGHT, top)
        part = np.s_[v0:v1, u0:u1]
        behind = np.repeat(np.repeat(scene[part], n, 0), n, 1)
        soft = 0.03 + 0.015 * float(np.linalg.norm(o))
        with np.errstate(invalid="ignore"):
            a = np.where(np.isfinite(near), smooth((behind - near + 2 * soft) / soft), 0)[..., None]
        light = float(np.clip(img[part].mean() / 150, 0.6, 1.1))                                      # match the scene
        mean = lambda q: q.reshape(v1 - v0, n, u1 - u0, n, -1).mean(axis=(1, 3))
        img[part] = img[part] * (1 - mean(a)) + mean(a * np.clip(colour * light, 0, 255))

    # --- the small map ----------------------------------------------------------------------

    def _inset(self, out, f) -> None:
        app, m, eng = self.app, self.app.mapper, self.app.engine
        side = int(out.shape[1] * 0.30)
        span = 7.0                                         # metres shown, the phone in the middle
        k = side / span
        x0, z0 = f.p[0] - span / 2, f.p[2] - span / 2
        c = m.params.cell
        gx = np.floor((x0 + (np.arange(side) + 0.5) / k - m.origin[0]) / c).astype(int)
        gz = np.floor((z0 + (np.arange(side) + 0.5) / k - m.origin[1]) / c).astype(int)
        st = np.pad(app.snapshot.states, 1, constant_values=2)
        s = st[np.clip(gz + 1, 0, m.rows + 1)[:, None], np.clip(gx + 1, 0, m.cols + 1)[None, :]]
        pic = np.full((side, side, 3), (58, 63, 70), np.uint8)
        pic[s == FREE] = (240, 242, 244)
        pic[s == BLOCKED] = (150, 158, 168)
        at = lambda x, z: (int((x - x0) * k), int((z - z0) * k))
        if eng is not None:
            for i, r in enumerate(app.ids):
                x, y = app.robot_xy(r, f.t)
                cv2.circle(pic, at(m.origin[0] + x * c, m.origin[1] + y * c), max(3, int(0.13 * k)), rgb(i), -1, cv2.LINE_AA)
        a = math.atan2(f.R[2, 2], f.R[0, 2])
        tip = [at(f.p[0] + q * math.cos(a + e), f.p[2] + q * math.sin(a + e)) for q, e in ((0.45, 0), (0.25, 2.4), (0.25, -2.4))]
        cv2.fillPoly(pic, [np.array(tip)], (210, 130, 20), cv2.LINE_AA)
        cv2.rectangle(pic, (0, 0), (side - 1, side - 1), (255, 255, 255), 2)
        b = int(out.shape[1] * 0.022)
        out[-b - side:-b, b:b + side] = pic
