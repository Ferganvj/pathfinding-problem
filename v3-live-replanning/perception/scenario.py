"""A scripted tabletop session for perception tests and the demo, with exact ground truth.

About 6 seconds at 30 fps, in the order a real session might go:
  empty table (the reference) → robots put down → a box placed by hand →
  lighting dims → a hand hides a robot → a tall box placed → the first box taken away →
  two corner markers covered for a moment (the table pose is lost) → quiet.

`truth_cells` turns the truth into per-cell expectations: which cells hold an
object, and which cells it may *appear* to cover from the camera's viewpoint (a
tall box's top projects beyond its footprint).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .rig import Pose, TableSpec
from .synth import Box, Hand, Robot, Scene

FPS = 30.0
REFERENCE_FRAMES = 10                    # frames 0..9: empty table, used for the reference


@dataclass
class Truth:
    frame: int
    scene: Scene
    resting: List[Box]                   # boxes standing on the table (not held)
    hidden_robots: List[int] = field(default_factory=list)
    healthy: bool = True
    events: List[str] = field(default_factory=list)

    @property
    def t(self) -> float:
        return self.frame / FPS


def _lerp(a, b, u):
    u = min(max(u, 0.0), 1.0)
    return a + (b - a) * u


def table_session() -> List[Truth]:
    robots = [Robot(10, 75, 75, 0), Robot(11, 525, 325, 30), Robot(12, 575, 125, 90)]
    box_a = Box(160, 110, 230, 170, 40, (60, 95, 150))
    box_b = Box(330, 230, 395, 320, 80, (40, 60, 120))
    out: List[Truth] = []

    def hand_path(f, f0, f1, start, end):
        if f0 <= f <= f1:
            u = (f - f0) / max(f1 - f0, 1)
            return Hand(_lerp(start[0], end[0], u), _lerp(start[1], end[1], u))
        return None

    for f in range(190):
        sc = Scene()
        ev: List[str] = []
        if f >= 10:
            sc.robots = list(robots)
        if f == 10:
            ev.append("robots put down")
        boxes: List[Box] = []
        # box A: carried in 30-44, placed at 44; taken away at 132
        h = hand_path(f, 30, 44, (-90, 140), (195, 140)) or hand_path(f, 45, 58, (195, 140), (260, -120))
        if 44 <= f < 132:
            boxes.append(box_a)
        if f == 44:
            ev.append("box A placed")
        # lighting dims 70-90 by 15 %
        sc.gain = _lerp(1.0, 0.85, (f - 70) / 20)
        if f == 70:
            ev.append("lighting starts to dim")
        # a hand hovers over robot 11, hiding its marker, 95-110
        hidden: List[int] = []
        h2 = hand_path(f, 88, 94, (700, 420), (525, 330))
        if 94 < f <= 110:
            h2 = Hand(525, 330, height=85)
        if 95 <= f <= 110:
            hidden.append(11)
        if f == 95:
            ev.append("hand hides robot 11")
        h3 = hand_path(f, 111, 116, (525, 330), (700, 420))
        # box B: placed by a hand 112-120 at 120
        h4 = hand_path(f, 112, 120, (362, 500), (362, 275)) or hand_path(f, 121, 127, (362, 275), (362, 520))
        if f >= 120:
            boxes.append(box_b)
        if f == 120:
            ev.append("tall box B placed")
        # box A taken away: hand 126-131 in, box gone at 132, hand out 132-138
        h5 = hand_path(f, 126, 131, (-90, 140), (195, 140)) or hand_path(f, 132, 138, (195, 140), (-90, 140))
        if f == 132:
            ev.append("box A taken away")
        # corner markers 0 and 1 covered 150-156
        if 150 <= f <= 156:
            sc.cover_corners = (0, 1)
        if f == 150:
            ev.append("two corner markers covered")
        sc.hands = [x for x in (h, h2, h3, h4, h5) if x is not None]
        sc.boxes = boxes
        # a hidden robot's marker isn't visible, but the robot is still there
        out.append(Truth(f, sc, list(boxes), hidden, healthy=not (150 <= f <= 156), events=ev))
    return out


def _raster(spec: TableSpec, polys: Sequence[np.ndarray], px_per_mm: float = 1.0) -> np.ndarray:
    h, w = int(spec.height_mm * px_per_mm), int(spec.width_mm * px_per_mm)
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.fillConvexPoly(m, cv2.convexHull((np.asarray(p) * px_per_mm).astype(np.int32)), 1)
    return cv2.resize(m.astype(np.float32), (spec.cols, spec.rows), interpolation=cv2.INTER_AREA)


def _to_table(C: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Where the camera ray through 3D points P meets the table (z = 0)."""
    t = -C[2] / (P[:, 2] - C[2])
    return (C[None, :2] + (P[:, :2] - C[None, :2]) * t[:, None])


def box_cells(spec: TableSpec, pose: Pose, box: Box) -> Tuple[np.ndarray, np.ndarray]:
    """(footprint share per cell, apparent share per cell from the camera's viewpoint)."""
    foot = np.array([[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]], float)
    top3 = np.column_stack([foot, np.full(4, -box.height)])
    top = _to_table(pose.centre, top3)
    return _raster(spec, [foot]), _raster(spec, [np.concatenate([foot, top])])


def hand_cells(spec: TableSpec, pose: Pose, hand: Hand) -> np.ndarray:
    """Share of each cell the hand appears to cover, seen from the camera."""
    rx, ry, rz = hand.radii
    u, v = np.meshgrid(np.linspace(0, np.pi, 9), np.linspace(0, 2 * np.pi, 16))
    P = np.stack([hand.x + rx * np.sin(u) * np.cos(v), hand.y + ry * np.sin(u) * np.sin(v),
                  -hand.height + rz * np.cos(u)], -1).reshape(-1, 3)
    return _raster(spec, [_to_table(pose.centre, P)])
