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


# Box colours (BGR) for the colour variants of the session. The table top is about (196, 204, 208).
COLOURS = {
    "cardboard": ((60, 95, 150), (40, 60, 120)),
    "grey": ((120, 124, 126), (90, 92, 95)),            # mid and dark grey: as dark as a shadow, no colour
    "table-like": ((176, 186, 192), (160, 170, 178)),   # close to the table: Lab distance about 8 and 16
}


def table_session(colours: str = "cardboard") -> List[Truth]:
    robots = [Robot(10, 75, 75, 0), Robot(11, 525, 325, 30), Robot(12, 575, 125, 90)]
    ca, cb = COLOURS[colours]
    box_a = Box(160, 110, 230, 170, 40, ca)
    box_b = Box(330, 230, 395, 320, 80, cb)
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


def score_session(truth, frames, params=None, rig=None, model=None):
    """Run perception over the session and check every frame against the truth.

    Returns lists of (frame, cell) for obstacle cells reported FREE ("missed") and
    free cells reported BLOCKED ("false"), plus robot-position, hidden-robot and
    health errors, marker drop-outs and per-frame timings. Cells next to a hand or
    just after a lost pose get a grace period; see the conditions below."""
    from .pipeline import DetectParams, Perception
    from .synth import default_rig
    from world import BLOCKED, FREE, UNKNOWN
    SPEC, CAM, POSE = rig or default_rig()
    per = Perception(SPEC, CAM, params or DetectParams())
    per.set_model(model)                             # only used with params.learned
    ok, msg = per.capture_reference(frames[:REFERENCE_FRAMES])
    assert ok, msg
    last_hand = {}
    since_unhealthy = 10 ** 6
    seen_boxes = []                                  # (frame, apparent cells) of every resting box
    report = {"missed": [], "false": [], "robots": [], "hidden": [], "health": [], "times": [],
              "dropped": [], "robot_frames": 0, "hidden_free": []}
    for f in range(REFERENCE_FRAMES, len(frames)):
        tr = truth[f]
        snap = per.process(frames[f], tr.t)
        report["times"].append(snap.timings.get("total", 0.0))
        if snap.healthy != tr.healthy:
            report["health"].append(f)
        if not snap.healthy:
            assert (snap.states == UNKNOWN).all()
            since_unhealthy = 0
            continue
        since_unhealthy += 1
        for h in tr.scene.hands:
            for y, x in zip(*np.nonzero(hand_cells(SPEC, POSE, h) > 0)):
                last_hand[(x, y)] = f
        foot = np.zeros((SPEC.rows, SPEC.cols))
        for b in tr.resting:
            fo, ap = box_cells(SPEC, POSE, b)
            foot = np.maximum(foot, fo)
            seen_boxes.append((f, ap))
        near = np.zeros_like(foot, bool)            # cells a box covered (as seen) in the last 12 frames
        for g, ap in seen_boxes:
            if f - g <= 12:
                near |= ap > 0
        for y in range(SPEC.rows):
            for x in range(SPEC.cols):
                st = snap.states[y, x]
                quiet = f - last_hand.get((x, y), -99) > 4 and since_unhealthy > 12
                settled = f - last_hand.get((x, y), -99) > 14 and since_unhealthy > 12
                if foot[y, x] >= 0.10 and quiet and st == FREE:
                    report["missed"].append((f, (x, y)))
                if not near[y, x] and settled and st == BLOCKED:
                    report["false"].append((f, (x, y)))
        hidden = set(tr.hidden_robots)
        under_hand = np.zeros((SPEC.rows, SPEC.cols), bool)
        for h in tr.scene.hands:
            under_hand |= hand_cells(SPEC, POSE, h) > 0
        # a hand also hides markers on top of robots beside the cells it covers on the table
        under_hand = cv2.dilate(under_hand.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        for r in tr.scene.robots:
            cx, cy = SPEC.cell_of(r.x, r.y)
            got = snap.robots.get(r.marker_id)
            if under_hand[cy, cx] and r.marker_id not in hidden:
                # a passing hand may or may not hide the marker: either seen right, or hidden and unknown
                if got is None and snap.states[cy, cx] != UNKNOWN:
                    report["hidden"].append((f, r.marker_id))
                    if snap.states[cy, cx] == FREE:
                        report["hidden_free"].append((f, r.marker_id))
                elif got is not None and got.cell != (cx, cy):
                    report["robots"].append((f, r.marker_id))
                continue
            if r.marker_id in hidden:
                if r.marker_id in snap.robots or snap.states[cy, cx] != UNKNOWN:
                    report["hidden"].append((f, r.marker_id))
                if r.marker_id not in snap.robots and snap.states[cy, cx] == FREE:
                    report["hidden_free"].append((f, r.marker_id))
                continue
            report["robot_frames"] += 1
            if got is None:
                # a missed detection must leave the robot's cell UNKNOWN, never FREE
                report["dropped"].append((f, r.marker_id))
                if snap.states[cy, cx] != UNKNOWN:
                    report["hidden"].append((f, r.marker_id))
                if snap.states[cy, cx] == FREE:                 # the safety failure: BLOCKED is still safe
                    report["hidden_free"].append((f, r.marker_id))
            elif got.cell != (cx, cy) or np.hypot(got.xy_mm[0] - r.x, got.xy_mm[1] - r.y) > 3:
                report["robots"].append((f, r.marker_id))
    return report


def beside_session(model=None, effect: str = "indoor", params=None) -> int:
    """A robot drives up to a grey box and stops right beside it, on the shadow side and on the
    other, with nobody else on the table. Returns in how many frames the box's cell was reported FREE."""
    from .pipeline import DetectParams, Perception
    from .synth import Realism, Renderer, default_rig
    from world import FREE
    spec, cam, pose = default_rig()
    params = params or DetectParams(lighting="local", robot_shadows=True, edges=True, marker_retry=True, learned=True)
    free = 0
    for side, light in ((1, 180.0), (1, 0.0), (-1, 180.0)):              # which side the box is on; where the light is
        for grey in ((120, 124, 126), (90, 90, 92), (185, 190, 194)):
            real = Realism.preset("off" if effect == "none" else effect)
            real.light_azimuth_deg = light
            rend = Renderer(spec, cam, pose, seed=3, realism=real)
            per = Perception(spec, cam, params)
            per.set_model(model)
            ok, msg = per.capture_reference([rend.render(Scene()) for _ in range(3)])
            assert ok, msg
            box = Box(300 + side * 55 - 20, 205, 300 + side * 55 + 20, 245, 40, grey)
            cell = spec.cell_of(300 + side * 55, 225)
            for i in range(28):                              # drives up in a third of a second, then stands
                x = 300 - side * 120 * max(0.0, 1 - i / 10)
                snap = per.process(rend.render(Scene(boxes=[box], robots=[Robot(10, x, 225)])), i / 30)
                free += int(i > 3 and snap.states[cell[1], cell[0]] == FREE)
    return free
