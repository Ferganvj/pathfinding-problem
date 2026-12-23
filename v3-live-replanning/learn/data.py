"""Labelled frames from the virtual table.

A *session* is one table with its own light, camera quality and reference photo;
a few random scenes are rendered in it. The renderer knows which pixels show the
table top, so every tile gets an exact label that owes nothing to the classical
pipeline. Tiles on an object's edge or under a robot are left out ("ignore").

Splits are by session, never by frame. The named kinds of session are the test
slices from PLAN.md. "new" has objects in colours and sizes that training never
contains.
"""
from __future__ import annotations

import colorsys
import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

KINDS = ("clean", "shadows", "hands", "pale", "grey", "new", "drift", "phone", "harsh")
TRAIN_KINDS = tuple(k for k in KINDS if k != "new") + ("mixed", "mixed", "mixed", "mixed")
TABLE_BGR = (196, 204, 208)


@dataclass
class Frames:
    """Arrays with one row per frame."""
    session: np.ndarray                  # int
    kind: np.ndarray                     # str
    features: np.ndarray                 # float16 (n, rows·5, cols·5, F)
    tiles: np.ndarray                    # int8: 1 not floor, 0 floor, -1 ignore
    occupied: np.ndarray                 # bool per cell: something stands or hovers here
    empty: np.ndarray                    # bool per cell: only table top visible
    classical: np.ndarray                # bool per cell: the classical pipeline blocks it
    normal: np.ndarray                   # bool per cell: passes the empty-table check

    def __len__(self):
        return len(self.session)

    def pick(self, index) -> "Frames":
        return Frames(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @staticmethod
    def join(parts: Sequence["Frames"]) -> "Frames":
        return Frames(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Frames)})

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @staticmethod
    def load(path) -> "Frames":
        with np.load(path, allow_pickle=False) as z:
            return Frames(**{f.name: z[f.name] for f in fields(Frames)})

    def digest(self) -> str:
        h = hashlib.sha256()
        for f in fields(self):
            h.update(np.ascontiguousarray(getattr(self, f.name)).tobytes())
        return h.hexdigest()


def _colour(rng, kind: str) -> Tuple[int, int, int]:
    if kind == "pale":
        return tuple(int(np.clip(c + rng.uniform(-22, 6) + rng.uniform(-4, 4), 0, 255)) for c in TABLE_BGR)
    if kind == "grey":
        g = rng.uniform(50, 185)
        return tuple(int(np.clip(g + rng.uniform(-4, 4), 0, 255)) for _ in range(3))
    if kind == "new":                                    # saturated greens to purples: never in training
        r, g, b = colorsys.hsv_to_rgb(rng.uniform(0.25, 0.85), rng.uniform(0.5, 0.95), rng.uniform(0.3, 0.95))
    else:                                                # reds, browns, yellows: cardboard and the like
        r, g, b = colorsys.hsv_to_rgb(rng.uniform(-0.05, 0.17) % 1, rng.uniform(0.15, 0.8), rng.uniform(0.25, 0.9))
    return int(b * 255), int(g * 255), int(r * 255)


def random_realism(rng, kind: str):
    from perception.synth import Realism
    light = dict(light_azimuth_deg=float(rng.uniform(0, 360)), light_elevation_deg=float(rng.uniform(35, 75)))
    if kind == "clean":
        return Realism()
    if kind in ("shadows", "hands", "new", "grey", "pale"):
        return Realism(shadows=float(rng.uniform(0.2, 0.6)), uneven=float(rng.uniform(0, 0.15)), **light)
    if kind == "drift":
        return Realism(uneven=float(rng.uniform(0.1, 0.3)), drift_s=float(rng.uniform(4, 20)), flicker=0.03, **light)
    if kind == "phone":
        return Realism(shadows=float(rng.uniform(0.25, 0.45)), uneven=0.15, flicker=0.02,
                       blur_px=float(rng.uniform(0.6, 1.0)), jpeg=int(rng.integers(60, 85)), **light)
    if kind == "harsh":
        return Realism(shadows=float(rng.uniform(0.45, 0.6)), uneven=0.3, drift_s=20.0, flicker=0.04,
                       blur_px=1.2, jpeg=50, **light)
    return Realism(shadows=float(rng.choice([0, rng.uniform(0.15, 0.6)])), uneven=float(rng.uniform(0, 0.3)),
                   drift_s=float(rng.choice([0, rng.uniform(4, 30)])), flicker=float(rng.uniform(0, 0.04)),
                   blur_px=float(rng.choice([0, rng.uniform(0.3, 1.2)])),
                   jpeg=int(rng.choice([0, rng.integers(45, 95)])), **light)


def random_scene(rng, kind: str, spec):
    from perception.synth import Box, Hand, Robot, Scene
    W, H = spec.width_mm, spec.height_mm
    boxes = []
    for _ in range(int(rng.integers(0, 4)) if kind == "hands" else int(rng.integers(1, 5))):
        big = kind == "new" and rng.random() < 0.5
        w, d = (rng.uniform(130, 190), rng.uniform(15, 30)) if big else rng.uniform(25, 120, 2)
        if rng.random() < 0.5:
            w, d = d, w
        x, y = rng.uniform(-w / 3, W - 2 * w / 3), rng.uniform(-d / 3, H - 2 * d / 3)
        look = kind if kind in ("pale", "grey", "new") else str(rng.choice(["warm", "warm", "grey", "pale"]))
        boxes.append(Box(x, y, x + w, y + d, float(rng.uniform(8, 110)), _colour(rng, look)))
    robots, ids = [], list(spec.robot_ids)
    for _ in range(int(rng.integers(0, 4))):
        x, y = rng.uniform(25, W - 25), rng.uniform(25, H - 25)
        if all(not (b.x0 - 25 < x < b.x1 + 25 and b.y0 - 25 < y < b.y1 + 25) for b in boxes) \
                and all(np.hypot(x - r.x, y - r.y) > 45 for r in robots):
            robots.append(Robot(ids.pop(int(rng.integers(len(ids)))), float(x), float(y), float(rng.uniform(0, 360))))
    hands = []
    if rng.random() < (1.0 if kind == "hands" else 0.2):
        hands.append(Hand(float(rng.uniform(-40, W + 40)), float(rng.uniform(-40, H + 40)), float(rng.uniform(40, 140))))
    return Scene(boxes=boxes, robots=robots, hands=hands, gain=float(rng.uniform(0.85, 1.08)))


def tile_truth(per, objects: np.ndarray, spec):
    """Labels from the renderer's own object mask, in the top-down view of `per` (a Perception)."""
    from .features import TILES_PER_CELL
    seen = cv2.remap(objects.astype(np.float32), *per._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    robot = per.last_robot_mask.astype(np.float32)
    seen = np.where(robot > 0, 0, seen)
    shape = (spec.cols * TILES_PER_CELL, spec.rows * TILES_PER_CELL)
    share, under = (cv2.resize(a, shape, interpolation=cv2.INTER_AREA) for a in (seen, robot))
    tiles = np.where(share > 0.35, 1, np.where(share < 0.02, 0, -1)).astype(np.int8)
    tiles[under > 0.02] = -1
    cells = cv2.resize(seen, (spec.cols, spec.rows), interpolation=cv2.INTER_AREA)
    with_robot = cv2.resize(robot, (spec.cols, spec.rows), interpolation=cv2.INTER_AREA) > 0
    return tiles, cells >= 0.04, (cells < 0.002) & ~with_robot


def make_session(job) -> Optional[Frames]:
    """(session number, kind, frames) → labelled frames. The number is also the random seed."""
    from perception.pipeline import DetectParams, Perception
    from perception.synth import Renderer, Scene, default_rig
    number, kind, n = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng([number, 77])
    spec, cam, pose = default_rig()
    rend = Renderer(spec, cam, pose, seed=number, realism=random_realism(rng, kind))
    per = Perception(spec, cam, DetectParams(lighting="local", robot_shadows=True, edges=True, marker_retry=True))
    per.keep_features = True
    rend._frames = int(rng.integers(0, 600))
    ok, _ = per.capture_reference([rend.render(Scene()) for _ in range(6)])
    if not ok:
        return None
    rows: Dict[str, List] = {f.name: [] for f in fields(Frames)}
    for i in range(n):
        rend._frames += int(rng.integers(0, 150))        # time passes: drifting light moves on
        img = rend.render(random_scene(rng, kind, spec))
        per.forget_motion()                              # scenes don't follow from one another
        snap = per.process(img, 10.0 * i)
        if not snap.healthy:
            continue
        tiles, occupied, empty = tile_truth(per, rend.last_objects, spec)
        for name, value in dict(session=number, kind=kind, features=per.last_features.astype(np.float16), tiles=tiles,
                                occupied=occupied, empty=empty, classical=per.last_occupied,
                                normal=per.last_normal).items():
            rows[name].append(value)
    if not rows["session"]:
        return None
    return Frames(**{k: np.array(v) for k, v in rows.items()})


def make_frames(first: int, sessions: int, kinds: Sequence[str], frames: int = 8, workers: Optional[int] = 8) -> Frames:
    """`sessions` sessions numbered from `first`, taking kinds in turn."""
    jobs = [(first + i, kinds[i % len(kinds)], frames) for i in range(sessions)]
    if workers and workers > 1:
        import multiprocessing as mp
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            parts = list(ex.map(make_session, jobs))
    else:
        parts = [make_session(j) for j in jobs]
    return Frames.join([p for p in parts if p is not None])


def training_tiles(data: Frames, per_frame: int = 500, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """A sample of labelled tiles, half of them objects where there are enough."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for f, t in zip(data.features, data.tiles):
        for label in (0, 1):
            i = np.flatnonzero(t.ravel() == label)
            i = rng.permutation(i)[:per_frame // 2]
            xs.append(f.reshape(-1, f.shape[-1])[i])
            ys.append(np.full(len(i), label, np.float32))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)
