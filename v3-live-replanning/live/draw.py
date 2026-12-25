"""Draw the live view: the camera with the grid projected onto the table, and the
engine's map with the virtual robots. Shared by the live window (scripts/live.py)
and the perception GIF (scripts/record_perception.py).

Left: camera frame; BLOCKED cells dark, UNKNOWN cells amber, detected robot
markers ringed. Right: the map the engine plans on (camera walls hatched, UNKNOWN
cells amber), virtual robots with their routes and goal rings. `k` draws at
k-times size for smoothing down in recordings.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pygame

from perception.rig import CameraModel, Pose, TableSpec, project
from sim.draw import BORDER, GRIDC, INK, PAGE, PANEL, ROBOT_COLOURS, SUB, WALL, WALL_EDGE
from world import BLOCKED, UNKNOWN

W, H = 1280, 640
CAM_X, TOP = 24, 58
CAM_W, CAM_H = 800, 450
BLOCK_FILL, UNKNOWN_FILL, UNKNOWN_EDGE = (55, 65, 81), (214, 170, 92), (166, 124, 50)
UNKNOWN_SOFT = (247, 236, 214)
REAL_ROBOT = (75, 85, 99)
HATCH = (188, 194, 201)
STOP_INK = (150, 60, 40)


def hexrgb(h: str) -> Tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


class LiveView:
    def __init__(self, spec: TableSpec, cam: CameraModel, robot_ids: Sequence[str], k: int = 1):
        pygame.font.init()
        self.spec, self.cam, self.k = spec, cam, k
        font = lambda size, bold=False: pygame.font.SysFont("DejaVu Sans", size * k, bold=bold)
        self.f_title, self.f_chip, self.f_small, self.f_label = font(18, True), font(13), font(12), font(11, True)
        self.colours = {r: hexrgb(ROBOT_COLOURS[i % len(ROBOT_COLOURS)]) for i, r in enumerate(robot_ids)}
        self.sx = CAM_W / cam.size[0]
        self.gx0 = (CAM_X + CAM_W + 28) * k
        self.gy0 = (TOP + 40) * k
        self.cell = int((W - CAM_X - CAM_W - 28 - 24) / spec.cols) * k
        self._corners_pose = None
        self._corners: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}

    # --- geometry --------------------------------------------------------------------------

    def cam_rect(self) -> pygame.Rect:
        k = self.k
        return pygame.Rect(CAM_X * k, TOP * k, CAM_W * k, CAM_H * k)

    def screen_to_image(self, pos) -> Optional[Tuple[float, float]]:
        """Window point (unscaled) → camera pixel, or None outside the camera view."""
        x, y = pos
        if not (CAM_X <= x < CAM_X + CAM_W and TOP <= y < TOP + CAM_H):
            return None
        return (x - CAM_X) / self.sx, (y - TOP) / self.sx

    def screen_to_cell(self, pos) -> Optional[Tuple[int, int]]:
        """Window point (unscaled) → cell of the engine panel, or None outside it."""
        k = self.k
        cx, cy = int((pos[0] * k - self.gx0) // self.cell), int((pos[1] * k - self.gy0) // self.cell)
        return (cx, cy) if 0 <= cx < self.spec.cols and 0 <= cy < self.spec.rows else None

    def _cell_corners(self, pose: Pose):
        if self._corners_pose is not pose:
            s, k, c = self.spec, self.k, self.spec.cell_mm
            self._corners = {}
            for y in range(s.rows):
                for x in range(s.cols):
                    pts = [[x * c, y * c, 0], [(x + 1) * c, y * c, 0], [(x + 1) * c, (y + 1) * c, 0], [x * c, (y + 1) * c, 0]]
                    self._corners[(x, y)] = [(px * self.sx * k + CAM_X * k, py * self.sx * k + TOP * k)
                                             for px, py in project(self.cam, pose, pts)]
            self._corners_pose = pose
        return self._corners

    def gc(self, c, u: float = 0.0, to=None) -> Tuple[int, int]:
        x, y = c
        if to is not None:
            x, y = x + (to[0] - x) * u, y + (to[1] - y) * u
        return int(self.gx0 + x * self.cell + self.cell / 2), int(self.gy0 + y * self.cell + self.cell / 2)

    def text(self, screen, msg, f, col, xy, anchor="topleft"):
        img = f.render(msg, True, col)
        r = img.get_rect(**{anchor: xy})
        screen.blit(img, r)
        return r

    # --- drawing ---------------------------------------------------------------------------

    def draw(self, screen, image: Optional[np.ndarray], snap, engine, pose: Optional[Pose],
             title: str = "Camera → map → replan", status: str = "", info: str = "", event: str = "",
             help_line: str = "", log: Sequence[str] = (), caption: str = "") -> None:
        k, s = self.k, self.spec
        screen.fill(PAGE)
        self.text(screen, title, self.f_title, INK, (CAM_X * k, 18 * k))
        healthy = snap is not None and snap.healthy
        if status:
            self.text(screen, status, self.f_chip, INK if healthy else STOP_INK, (330 * k, 21 * k))
        if info:
            self.text(screen, info, self.f_chip, SUB, (620 * k, 21 * k))
        if event:
            self.text(screen, event, self.f_chip, SUB, ((W - 24) * k, 21 * k), "topright")
        rect = self.cam_rect()
        if image is not None:
            img = cv2.resize(image, (rect.w, rect.h), interpolation=cv2.INTER_AREA)
            surf = pygame.image.frombuffer(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes(), (rect.w, rect.h), "RGB")
            screen.blit(surf, rect.topleft)
        else:
            pygame.draw.rect(screen, (40, 44, 48), rect)
            self.text(screen, "Waiting for the camera…", self.f_chip, (220, 224, 228), rect.center, "center")
        if snap is not None and pose is not None:
            corners = self._cell_corners(pose)
            over = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            for (x, y), poly in corners.items():
                st = snap.states[y, x]
                if st == BLOCKED:
                    pygame.draw.polygon(over, BLOCK_FILL + (120,), poly)
                elif st == UNKNOWN:
                    pygame.draw.polygon(over, UNKNOWN_FILL + (105,), poly)
                pygame.draw.polygon(over, (255, 255, 255, 70), poly, k)
            screen.blit(over, (0, 0))
            for mid, r in snap.robots.items():
                px = project(self.cam, pose, [[r.xy_mm[0], r.xy_mm[1], -s.robot_height_mm]])[0]
                c = (int(px[0] * self.sx * k + CAM_X * k), int(px[1] * self.sx * k + TOP * k))
                pygame.draw.circle(screen, (255, 255, 255), c, 17 * k, 3 * k)
                self.text(screen, f"robot {mid}", self.f_label, (255, 255, 255), (c[0], c[1] - 20 * k), "midbottom")
        pygame.draw.rect(screen, BORDER, rect, k)
        if caption:
            self.text(screen, caption, self.f_small, SUB, (CAM_X * k, (TOP + CAM_H + 8) * k))
        for i, line in enumerate(log[:4]):
            self.text(screen, line, self.f_small, SUB if i else INK, (CAM_X * k, (TOP + CAM_H + 30 + 18 * i) * k))
        self._draw_map(screen, snap, engine)
        if help_line:
            self.text(screen, help_line, self.f_small, SUB, (CAM_X * k, (H - 24) * k))

    def _draw_map(self, screen, snap, eng) -> None:
        k, s, cell = self.k, self.spec, self.cell
        gx0, gy0 = self.gx0, self.gy0
        self.text(screen, "What the engine plans on", self.f_chip, INK, (gx0, (TOP + 6) * k))
        gw, gh = cell * s.cols, cell * s.rows
        pygame.draw.rect(screen, PANEL, (gx0, gy0, gw, gh))
        for y in range(s.rows):
            for x in range(s.cols):
                rect = (gx0 + x * cell, gy0 + y * cell, cell, cell)
                if (x, y) in eng.walls:
                    pygame.draw.rect(screen, WALL, rect)
                    for d in range(-cell, cell, 6 * k):
                        pygame.draw.line(screen, HATCH, (rect[0] + max(d, 0), rect[1] + max(-d, 0)),
                                         (rect[0] + min(d + cell, cell), rect[1] + min(cell - d, cell)), k)
                    pygame.draw.rect(screen, WALL_EDGE, rect, k)
                elif (x, y) in eng.dynamic:
                    pygame.draw.rect(screen, UNKNOWN_SOFT, rect)
                    pygame.draw.rect(screen, UNKNOWN_EDGE, rect, k)
                else:
                    pygame.draw.rect(screen, GRIDC, rect, k)
        now = eng.tick_no
        for (x, y), windows in getattr(eng, "forecast", {}).items():   # sooner is stronger
            if (x, y) not in eng.walls:
                soon = max(0.0, 1.0 - max(0, min(a for a, _ in windows) - now) / 15)
                tint = pygame.Surface((cell, cell), pygame.SRCALPHA)
                tint.fill(UNKNOWN_EDGE + (int(25 + 75 * soon),))
                screen.blit(tint, (gx0 + x * cell, gy0 + y * cell))
        for x, y in getattr(eng, "passing", ()):
            if (x, y) not in eng.walls:
                pygame.draw.rect(screen, UNKNOWN_EDGE, (gx0 + x * cell, gy0 + y * cell, cell, cell), 2 * k)
        if snap is not None:
            for mid, r in snap.robots.items():
                pygame.draw.circle(screen, REAL_ROBOT, self.gc(r.cell), int(cell * 0.32))
                self.text(screen, str(mid), self.f_label, (255, 255, 255), self.gc(r.cell), "center")
        for rid, col in self.colours.items():
            if rid not in eng.pos:
                continue
            pygame.draw.circle(screen, col, self.gc(eng.goals[rid]), int(cell * 0.30), 2 * k)
            path = [eng.pos[rid]]
            for c in (eng.plan_paths[rid][eng.progress[rid]:] if eng.plan_paths is not None else []):
                if c != path[-1]:
                    path.append(c)
            if len(path) > 1:
                pygame.draw.lines(screen, col, False, [self.gc(c) for c in path], 3 * k)
        for rid, col in self.colours.items():
            if rid not in eng.pos:
                continue
            pos = eng.pos[rid]
            if rid in eng.moving:
                _, left, tgt = eng.moving[rid]
                c = self.gc(pos, 1 - left / eng.speeds[rid], tgt)
            else:
                c = self.gc(pos)
            pygame.draw.circle(screen, col, c, int(cell * 0.34))
            if eng.stall.get(rid, 0) > 0 or rid in getattr(eng, "halted", ()):
                pygame.draw.circle(screen, INK, c, int(cell * 0.44), 2 * k)
            self.text(screen, rid, self.f_label, (255, 255, 255), c, "center")
        pygame.draw.rect(screen, BORDER, (gx0, gy0, gw, gh), k)
        ly = gy0 + gh + 22 * k
        items = [("Blocked", "wall"), ("Unknown: robots keep out", "unknown"), ("Where it is heading", "heading"), ("Real robot (camera)", "real"),
                 ("Virtual robot · goal ring", "virtual"), ("Stopped", "stopped")]
        first = next(iter(self.colours.values()), (37, 99, 184))
        second = list(self.colours.values())[1] if len(self.colours) > 1 else first
        for j, (label, kind) in enumerate(items):
            y = ly + j * 24 * k
            box = (gx0, y, 16 * k, 16 * k)
            if kind == "wall":
                pygame.draw.rect(screen, WALL, box)
                pygame.draw.rect(screen, WALL_EDGE, box, k)
            elif kind == "unknown":
                pygame.draw.rect(screen, UNKNOWN_SOFT, box)
                pygame.draw.rect(screen, UNKNOWN_EDGE, box, k)
            elif kind == "heading":
                tint = pygame.Surface(box[2:], pygame.SRCALPHA)
                tint.fill(UNKNOWN_EDGE + (70,))
                screen.blit(tint, box[:2])
            elif kind == "real":
                pygame.draw.circle(screen, REAL_ROBOT, (gx0 + 8 * k, y + 8 * k), 8 * k)
            elif kind == "virtual":
                pygame.draw.circle(screen, first, (gx0 + 8 * k, y + 8 * k), 8 * k)
            else:
                pygame.draw.circle(screen, second, (gx0 + 8 * k, y + 8 * k), 6 * k)
                pygame.draw.circle(screen, INK, (gx0 + 8 * k, y + 8 * k), 9 * k, k)
            self.text(screen, label, self.f_small, SUB, (gx0 + 26 * k, y))
