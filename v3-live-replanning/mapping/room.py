"""A rendered room and a walk through it, where the right map is known exactly.

Everything is a box: walls, furniture, a person. Each depth picture comes from casting
one ray per pixel. The noise is a guess at how a phone's LiDAR behaves (error growing
with distance, blurred edges, nothing beyond 5 m), not a measurement of one.

`Drift` bends the reported positions the way phone tracking does on a long walk, so its
effect on the map can be measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .walk import WalkFrame

DEPTH_SIZE = (256, 192)                      # width, height, as the iPhone gives
FOCAL = 1440 / 1920 * 256                    # pixels; roughly an iPhone's main camera


@dataclass
class Block:
    x: float                                 # centre, metres
    z: float
    w: float                                 # size along x and z before turning
    d: float
    y0: float = 0.0                          # bottom and top above the floor
    y1: float = 0.8
    turn: float = 0.0                        # degrees
    colour: Tuple[int, int, int] = (150, 140, 125)     # RGB
    name: str = ""

    def inside(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Which floor points lie under or in this block."""
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        dx, dz = x - self.x, z - self.z
        return (np.abs(c * dx + s * dz) <= self.w / 2) & (np.abs(-s * dx + c * dz) <= self.d / 2)


def table(x, z, w, d, turn=0.0, colour=(150, 112, 78)) -> List[Block]:
    """A table: a top at 0.74 m and four legs a small robot can drive between."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    out = [Block(x, z, w, d, 0.70, 0.74, turn, colour, "table top")]
    for i in (-1, 1):
        for j in (-1, 1):
            a, b = i * (w / 2 - 0.05), j * (d / 2 - 0.05)
            out.append(Block(x + c * a - s * b, z + s * a + c * b, 0.06, 0.06, 0.0, 0.70, turn, colour, "table leg"))
    return out


@dataclass
class Room:
    width: float
    depth: float
    blocks: List[Block] = field(default_factory=list)
    height: float = 2.5
    person: Optional[Callable[[float], Optional[Tuple[float, float]]]] = None   # time -> where, or None
    outdoors: bool = False                   # no walls or ceiling, and paving instead of planks
    kerb: Optional[Tuple[float, float]] = None     # beyond this x, the ground is this much lower

    @property
    def sky(self) -> Tuple[int, int, int]:
        return (196, 212, 226) if self.outdoors else (232, 232, 230)

    def ground(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """The colour of the floor: planks, or paving slabs."""
        long, wide, col = (0.60, 0.40, (164, 162, 158)) if self.outdoors else (1.10, 0.14, (188, 156, 118))
        row = np.floor(z / wide)
        a = x / long + 0.37 * row
        tint = np.sin(row * 12.9898 + np.floor(a) * 78.233) * 43758.5453
        tint = 0.93 + 0.14 * (tint - np.floor(tint))
        near = np.minimum(np.abs(z / wide - np.round(z / wide)) * wide, np.abs(a - np.round(a)) * long)
        tint = tint * np.clip(0.72 + near / 0.012 * 0.28, 0.72, 1.0)
        out = np.array(col, np.float32) * tint[:, None]
        if self.kerb is not None:
            road = x > self.kerb[0]
            out[road] = np.array((96, 98, 102), np.float32) * (0.95 + 0.1 * np.modf(np.abs(tint[road]) * 9)[0][:, None])
        return out

    def __post_init__(self):
        if self.outdoors:
            self.walls = []
            return
        w, d, h, t = self.width, self.depth, self.height, 0.12
        grey = (205, 203, 198)
        self.walls = [Block(w / 2, -t / 2, w + 2 * t, t, 0, h, 0, grey, "wall"),
                      Block(w / 2, d + t / 2, w + 2 * t, t, 0, h, 0, grey, "wall"),
                      Block(-t / 2, d / 2, t, d, 0, h, 0, grey, "wall"),
                      Block(w + t / 2, d / 2, t, d, 0, h, 0, grey, "wall")]

    def solid(self, t: Optional[float] = None) -> List[Block]:
        """Everything in the room at time `t`; without a time, only what stays put."""
        out = self.walls + self.blocks
        at = self.person(t) if self.person is not None and t is not None else None
        if at is not None:
            out = out + [Block(at[0], at[1], 0.45, 0.30, 0.0, 1.7, 0.0, (92, 110, 140), "person")]
        return out

    def in_the_way(self, x: np.ndarray, z: np.ndarray, robot_height: float) -> np.ndarray:
        """Floor points a robot of this height can't be on: the true map."""
        out = (x < 0) | (z < 0) | (x > self.width) | (z > self.depth)
        for b in self.solid():
            if b.y0 < robot_height and b.y1 > 0.05:
                out |= b.inside(x, z)
        return out


def flat() -> Room:
    """An 8 × 6 m flat: two rooms joined by a doorway, with ordinary furniture."""
    wall, sofa, wood, dark = (205, 203, 198), (108, 122, 130), (150, 112, 78), (84, 80, 78)
    blocks = [Block(5.0, 1.15, 0.12, 2.30, 0, 2.5, 0, wall, "wall"),          # doorway from z = 2.3 to 3.3
              Block(5.0, 4.65, 0.12, 2.70, 0, 2.5, 0, wall, "wall"),
              Block(1.7, 5.45, 2.0, 0.9, 0, 0.8, 0, sofa, "sofa"),
              Block(0.25, 2.6, 0.4, 1.6, 0, 1.9, 0, wood, "bookcase"),
              Block(4.0, 4.9, 0.45, 0.45, 0, 0.45, 20, (176, 148, 104), "box"),
              Block(3.9, 0.35, 1.2, 0.5, 0, 0.55, 0, dark, "tv bench"),
              Block(7.0, 5.0, 1.6, 1.9, 0.0, 0.55, 0, (170, 172, 178), "bed"),
              Block(7.7, 1.1, 0.55, 1.2, 0, 2.0, 0, wood, "wardrobe"),
              Block(5.6, 5.6, 0.4, 0.4, 0, 0.5, 0, wood, "night stand")]
    blocks += table(2.3, 2.7, 1.4, 0.8, 15)
    return Room(8.0, 6.0, blocks)


STREET_WALK = ((1.4, 1.0), (1.5, 6.0), (1.2, 10.0), (1.6, 16.0), (1.4, 21.0))


def street() -> Room:
    """24 m of pavement, 2.8 m wide, between a house front and the road, whose surface is 12 cm lower."""
    brick, metal, bin_ = (164, 116, 96), (92, 98, 104), (70, 92, 78)
    blocks = [Block(-0.15, 12, 0.3, 26, 0, 5.0, 0, brick, "house"),
              Block(2.3, 4.0, 0.14, 0.14, 0, 4.0, 0, metal, "lamp post"),
              Block(0.45, 7.5, 0.6, 0.7, 0, 1.1, 0, bin_, "bin"),
              Block(2.2, 11.5, 0.5, 1.5, 0, 0.45, 0, (150, 112, 78), "bench"),
              Block(0.30, 14.2, 0.45, 0.45, 0, 0.5, 15, (150, 104, 80), "plant pot"),
              Block(2.3, 18.0, 0.14, 0.14, 0, 4.0, 0, metal, "lamp post"),
              Block(3.95, 6.0, 1.75, 4.2, -0.12, 1.45, 0, (96, 118, 146), "car"),
              Block(3.95, 13.5, 1.75, 4.2, -0.12, 1.5, 0, (176, 178, 182), "car")]
    return Room(2.8, 24.0, blocks, height=200.0, outdoors=True, kerb=(2.8, 0.12))


@dataclass
class Drift:
    scale: float = 1.0                       # distances come out this much longer
    turn_deg_per_m: float = 0.0              # the heading bends this much per metre walked
    rise_per_m: float = 0.0                  # the height creeps up
    hill: float = 0.0                        # not an error: the whole place slopes this much along z


def look(yaw_deg: float, pitch_deg: float, roll_deg: float = 90.0) -> np.ndarray:
    """Camera → world. Yaw 0 looks along +z, 90 along +x. Roll 90: a phone held upright."""
    y, p, r = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    forward = np.array([math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p)])
    down = np.array([0.0, -1.0, 0.0])
    right = np.cross(down, forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c, s = math.cos(r), math.sin(r)
    return np.stack([c * right + s * down, -s * right + c * down, forward], axis=1)


FLAT_WALK = ((1.2, 1.2), (3.2, 1.3), (3.9, 2.6), (3.2, 4.2), (1.2, 4.2), (1.1, 3.6), (3.4, 3.9), (4.2, 2.8),
             (5.7, 2.8), (6.6, 1.6), (6.4, 3.3), (5.6, 4.6), (5.8, 3.0), (4.3, 2.8), (3.3, 1.5), (1.2, 1.4))


class RoomWalk:
    """Walk through a room along a line, sweeping the phone from side to side."""

    def __init__(self, room: Room, path: Sequence[Tuple[float, float]] = FLAT_WALK, fps: float = 10.0,
                 speed: float = 0.6, height: float = 1.45, pitch: float = -38.0, sweep: float = 45.0,
                 noise: float = 0.01, drift: Drift = Drift(), seed: int = 0, colour: bool = False):
        self.room, self.fps, self.height, self.pitch, self.sweep = room, fps, height, pitch, sweep
        self.noise, self.drift, self.colour = noise, drift, colour
        self.rng = np.random.default_rng(seed)
        pts = np.asarray(path, float)
        legs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(legs)])
        self.length = float(s[-1])
        n = int(self.length / speed * fps) + 1
        at = np.linspace(0, self.length, n)
        self.xz = np.stack([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])], axis=1)
        self.walked = at
        ahead = np.stack([np.interp(np.minimum(at + 0.5, self.length), s, pts[:, i]) for i in (0, 1)], axis=1)
        step = ahead - self.xz
        yaw = np.degrees(np.unwrap(np.arctan2(step[:, 0], step[:, 1])))
        yaw[np.linalg.norm(step, axis=1) < 1e-6] = yaw[-2] if n > 1 else 0.0
        k = max(1, int(fps * 0.8)) | 1                       # people don't turn on the spot in one frame
        self.yaw = np.convolve(np.pad(yaw, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
        w, h = DEPTH_SIZE
        self.K = np.array([[FOCAL, 0, w / 2], [0, FOCAL, h / 2], [0, 0, 1.0]])
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        self.rays = np.stack([(u - w / 2) / FOCAL, (v - h / 2) / FOCAL, np.ones_like(u)], axis=-1)

    def __len__(self) -> int:
        return len(self.xz)

    def true_pose(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        t = i / self.fps
        yaw = self.yaw[i] + self.sweep * math.sin(2 * math.pi * t / 4.0)
        bob = 0.015 * math.sin(2 * math.pi * 1.8 * t)
        return look(yaw, self.pitch + 4 * math.sin(2 * math.pi * t / 5.3)), \
            np.array([self.xz[i, 0], self.height + bob, self.xz[i, 1]])

    def told_pose(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        """The pose the phone reports: the true one, bent by the drift so far."""
        R, p = self.true_pose(i)
        d, R0p = self.drift, self.true_pose(0)[1]
        if d == Drift():
            return R, p
        # heading error grows along the way, so the position error is the sum of small wrong steps
        turn = np.radians(d.turn_deg_per_m * self.walked[:i + 1])
        steps = np.diff(self.xz[:i + 1], axis=0)
        c, s = np.cos(turn[1:]), np.sin(turn[1:])
        x = R0p[0] + d.scale * float(np.sum(c * steps[:, 0] + s * steps[:, 1]))
        z = R0p[2] + d.scale * float(np.sum(-s * steps[:, 0] + c * steps[:, 1]))
        c, s = math.cos(turn[-1]), math.sin(turn[-1])
        Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        a = math.atan(d.hill)
        tilt = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
        return tilt @ Ry @ R, tilt @ np.array([x, p[1] + d.rise_per_m * self.walked[i], z])

    def frame(self, i: int) -> WalkFrame:
        t = i / self.fps
        R, p = self.true_pose(i)
        w, h = DEPTH_SIZE
        solid = self.room.solid(t)
        depth, which = cast(solid, p, self.rays @ R.T, self.room.height,
                            [window(b, p, R, self.K, w, h) for b in solid], self.room.kerb)
        image = self._paint(which, depth, t) if self.colour else None
        conf = np.full((h, w), 2, np.uint8)
        if self.noise > 0:
            edge = cv2.morphologyEx(depth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0.1 * depth
            blurred = cv2.blur(depth, (3, 3))                  # edges: a mix of near and far, as real sensors give
            depth = np.where(edge, blurred, depth)
            conf[edge] = self.rng.integers(0, 2, int(edge.sum()))
            slow = cv2.resize(self.rng.normal(0, 1, (12, 16)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            fast = self.rng.normal(0, 1, (h, w)).astype(np.float32)
            depth = depth * (1 + self.noise * (0.8 * slow + 0.6 * fast))
        far = depth > 5.0
        conf[far] = 0
        depth = np.where(far, 0, depth).astype(np.float32)
        Rt, pt = self.told_pose(i)
        return WalkFrame(t, depth, conf, self.K.copy(), Rt, pt, image)

    def frames(self) -> Iterator[WalkFrame]:
        for i in range(len(self)):
            yield self.frame(i)

    def view(self, i: int, width: int = 960) -> np.ndarray:
        """What the phone's video would show: larger, lit, and with a patterned floor. RGB."""
        t = i / self.fps
        R, p = self.true_pose(i)
        k = width / DEPTH_SIZE[0]
        w, h = width, int(DEPTH_SIZE[1] * k)
        u, v = np.meshgrid((np.arange(w) + 0.5) / k, (np.arange(h) + 0.5) / k)
        rays = np.stack([(u - self.K[0, 2]) / FOCAL, (v - self.K[1, 2]) / FOCAL, np.ones_like(u)], -1) @ R.T
        solid = self.room.solid(t)
        K = np.diag([k, k, 1.0]) @ self.K
        far, which = cast(solid, p, rays, self.room.height, [window(b, p, R, K, w, h) for b in solid], self.room.kerb)
        far = np.minimum(far, 60.0)
        at = p + far[..., None] * rays
        colours = np.array([(186, 160, 128), self.room.sky] + [b.colour for b in solid], np.float32)
        img = colours[which + 2]
        light = np.ones(which.shape, np.float32)
        ground = which == -2
        x, z = at[..., 0][ground], at[..., 2][ground]
        img[ground] = self.room.ground(x, z)
        for n, b in enumerate(solid):                        # which face was hit decides how light it is
            on = which == n
            if not on.any():
                continue
            c, s = math.cos(math.radians(b.turn)), math.sin(math.radians(b.turn))
            q = at[on]
            dx, dz = q[:, 0] - b.x, q[:, 2] - b.z
            off = np.stack([np.abs(np.abs(c * dx + s * dz) - b.w / 2), np.abs(q[:, 1] - b.y1),
                            np.abs(np.abs(-s * dx + c * dz) - b.d / 2)])
            light[on] = np.array([0.80, 1.05, 0.92])[off.argmin(axis=0)] * (0.86 + 0.14 * np.clip(q[:, 1] / 0.4, 0, 1))
        light *= np.clip(1.08 - 0.03 * far, 0.7, 1.05)
        return np.clip(img * light[..., None], 0, 255).astype(np.uint8)

    def _paint(self, which: np.ndarray, depth: np.ndarray, t: float) -> np.ndarray:
        """A plain shaded picture, turned upright. Only for showing."""
        solid = self.room.solid(t)
        colours = np.array([(188, 170, 146), (232, 232, 230)] + [b.colour for b in solid], np.float32)
        img = colours[which + 2]
        gy, gx = np.gradient(np.log(np.maximum(depth, 0.1)))
        shade = np.clip(1.0 - 9.0 * np.abs(gx) - 3.0 * np.abs(gy), 0.55, 1.0) * np.clip(1.12 - 0.07 * depth, 0.6, 1.05)
        return np.rot90(np.clip(img * shade[..., None], 0, 255).astype(np.uint8), 1)


def corners(b: Block) -> np.ndarray:
    c, s = math.cos(math.radians(b.turn)), math.sin(math.radians(b.turn))
    out = []
    for i in (-b.w / 2, b.w / 2):
        for j in (-b.d / 2, b.d / 2):
            out += [(b.x + c * i - s * j, y, b.z + s * i + c * j) for y in (b.y0, b.y1)]
    return np.array(out)


def window(b: Block, p: np.ndarray, R: np.ndarray, K: np.ndarray, w: int, h: int):
    """The part of the picture a block can appear in: (rows, columns), or None if it can't."""
    cam = (corners(b) - p) @ R
    if (cam[:, 2] <= 0.05).all():
        return None
    if (cam[:, 2] <= 0.05).any():                        # partly behind the camera: could be anywhere
        return slice(0, h), slice(0, w)
    u = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
    v = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
    u0, u1 = max(0, int(u.min()) - 1), min(w, int(u.max()) + 2)
    v0, v1 = max(0, int(v.min()) - 1), min(h, int(v.max()) + 2)
    return (slice(v0, v1), slice(u0, u1)) if u0 < u1 and v0 < v1 else None


def cast(blocks: Sequence[Block], p: np.ndarray, rays: np.ndarray, ceiling: float, windows=None, kerb=None):
    """Distance along each ray to the first thing hit, and what it was (-2 floor, -1 ceiling, else a block).

    `rays` is (H, W, 3) in world axes. `windows` limits each block to a part of the picture.
    """
    p = p.astype(np.float32)
    rays = rays.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        dy = rays[..., 1]
        best = np.where(dy < 0, -p[1] / dy, np.where(dy > 0, (ceiling - p[1]) / dy, np.float32(np.inf)))
        which = np.where(dy < 0, -2, -1)
        if kerb is not None:                                 # seen from the high side only
            lower = (dy < 0) & (p[0] + best * rays[..., 0] > kerb[0])
            best = np.where(lower, (-np.float32(kerb[1]) - p[1]) / dy, best)
        for k, b in enumerate(blocks):
            part = windows[k] if windows is not None else (slice(None), slice(None))
            if part is None:
                continue
            r = rays[part]
            c, s = np.float32(math.cos(math.radians(b.turn))), np.float32(math.sin(math.radians(b.turn)))
            ox, oz = p[0] - np.float32(b.x), p[2] - np.float32(b.z)
            o = (c * ox + s * oz, p[1], -s * ox + c * oz)
            d = (c * r[..., 0] + s * r[..., 2], r[..., 1], -s * r[..., 0] + c * r[..., 2])
            near = np.zeros(r.shape[:2], np.float32)
            far = np.full(r.shape[:2], np.inf, np.float32)
            for oi, di, lo, hi in zip(o, d, (-b.w / 2, b.y0, -b.d / 2), (b.w / 2, b.y1, b.d / 2)):
                a, e = (np.float32(lo) - oi) / di, (np.float32(hi) - oi) / di
                near = np.fmax(near, np.fmin(a, e))
                far = np.fmin(far, np.fmax(a, e))
            hit = (near <= far) & (near > 1e-6) & (near < best[part])
            best[part] = np.where(hit, near, best[part])
            which[part] = np.where(hit, k, which[part])
    return best, which
