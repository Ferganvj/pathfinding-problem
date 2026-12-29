"""Draw the walk: what the phone sees on the left, the map with the robots on the right."""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np
import pygame

from sim.draw import BORDER, HATCH, INK, LINE, PAGE, PANEL, ROBOT_COLOURS, SUB
from world import BLOCKED, FREE

from .app import RoomApp

W, H = 1280, 780
UNSEEN, FLOOR, SOLID, SQUARE = (232, 234, 237), (255, 255, 255), (214, 218, 223), (92, 101, 112)
PHONE = (176, 118, 20)
MAP = pygame.Rect(412, 84, 840, 640)
CAM = pygame.Rect(28, 84, 356, 0)


class RoomRenderer:
    def __init__(self, app: RoomApp, title: str = "Mapping a room", extent=None):
        """`extent`: x0, y0, x1, y1 in cells to always show; otherwise the view follows the map."""
        self.app, self.title, self.extent = app, title, extent
        pygame.font.init()
        f = lambda size, bold=False: pygame.font.SysFont("DejaVu Sans", size, bold=bold)
        self.f_title, self.f_body, self.f_small, self.f_bold, self.f_robot = f(17, True), f(13), f(11), f(13, True), f(10, True)
        self.surface = pygame.Surface((W, H))

    def text(self, msg, font, colour, xy, anchor="topleft"):
        img = font.render(msg, True, colour)
        self.surface.blit(img, img.get_rect(**{anchor: xy}))

    def picture(self, img: np.ndarray, box: pygame.Rect, label: str) -> int:
        h = int(box.w * img.shape[0] / img.shape[1])
        h = min(h, box.h) if box.h else h
        w = int(h * img.shape[1] / img.shape[0])
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        self.surface.blit(pygame.surfarray.make_surface(img.transpose(1, 0, 2)), (box.x, box.y))
        pygame.draw.rect(self.surface, BORDER, (box.x, box.y, w, h), 1)
        self.text(label, self.f_small, SUB, (box.x, box.y + h + 5))
        return w

    def frame(self) -> pygame.Surface:
        app, s = self.app, self.surface
        s.fill(PAGE)
        self.text(self.title, self.f_title, INK, (28, 24))
        c, eng = app.counts(), app.engine
        area = app.mapper.params.cell ** 2
        note = app.snapshot.note if app.snapshot is not None and not app.snapshot.healthy else ""
        facts = [("Floor found", f"{c['free'] * area:.1f} m²"), ("Plans", str(eng.plan_version if eng else 0)),
                 ("Goals reached", str(app.arrivals)),
                 ("State", note.capitalize() if note else ("Driving" if eng else "Looking around"))]
        x = W - 28
        for k, v in reversed(facts):
            w = max(self.f_small.size(k)[0], self.f_bold.size(v)[0])
            self.text(k, self.f_small, SUB, (x - w, 18))
            self.text(v, self.f_bold, INK, (x - w, 34))
            x -= w + 34
        pygame.draw.line(s, LINE, (0, 64), (W, 64))

        f = app.frame
        if f is not None:
            d = np.where(f.depth > 0, 1 - np.clip(f.depth / 5.0, 0, 1), 0)
            depth = np.repeat((np.rot90(d, 1) * 215 + 20).astype(np.uint8)[..., None], 3, axis=2)
            w = 171
            if f.image is not None:
                self.picture(f.image, pygame.Rect(28, 84, w, 0), "Colour (not used)")
                self.picture(depth, pygame.Rect(28 + w + 12, 84, w, 0), "Depth (lighter = nearer)")
            else:
                self.picture(depth, pygame.Rect(28, 84, 354, 0), "Depth (lighter = nearer)")
        self._robots_list(eng)
        self._map()
        return s

    def _robots_list(self, eng) -> None:
        y = 356 if self.app.frame is not None and self.app.frame.image is not None else 590
        self.text("Robots", self.f_bold, INK, (28, y))
        if eng is None:
            self.text("Start once there is enough floor", self.f_body, SUB, (28, y + 24))
            return
        for i, r in enumerate(self.app.ids):
            yy = y + 26 + 23 * i
            pygame.draw.circle(self.surface, pygame.Color(ROBOT_COLOURS[i % 8]), (36, yy + 8), 6)
            state = "Stopped" if r in eng.halted else "Moving" if r in eng.moving else \
                "Arrived" if eng.pos[r] == eng.goals[r] else "Waiting"
            self.text(r, self.f_bold, INK, (52, yy))
            self.text(state, self.f_body, SUB, (86, yy))

    def _map(self) -> None:
        app, s, m = self.app, self.surface, self.app.mapper
        pygame.draw.rect(s, PANEL, MAP.inflate(16, 16), border_radius=8)
        pygame.draw.rect(s, LINE, MAP.inflate(16, 16), 1, border_radius=8)
        self._legend()
        if app.snapshot is None or m.origin is None:
            return
        x0, y0, x1, y1 = self.extent or m.known_box(margin=2)
        k = min(MAP.w / (x1 - x0), MAP.h / (y1 - y0))
        ox, oy = MAP.x + (MAP.w - k * (x1 - x0)) / 2, MAP.y + (MAP.h - k * (y1 - y0)) / 2
        at = lambda x, y: (int(round(ox + (x - x0) * k)), int(round(oy + (y - y0) * k)))
        s.set_clip(MAP)
        st = app.snapshot.states
        pygame.draw.rect(s, UNSEEN, (*at(x0, y0), int(k * (x1 - x0)), int(k * (y1 - y0))))
        for y in range(max(0, y0), min(y1, m.rows)):
            for x in range(max(0, x0), min(x1, m.cols)):
                if st[y, x] in (FREE, BLOCKED):
                    a, b = at(x, y), at(x + 1, y + 1)
                    r = pygame.Rect(*a, b[0] - a[0], b[1] - a[1])
                    pygame.draw.rect(s, FLOOR if st[y, x] == FREE else SOLID, r)
                    pygame.draw.rect(s, LINE, r, 1)
        n = m.per_cell                                   # the 5 cm squares show real shapes
        ys, xs = np.nonzero(m.hit >= m.params.hits)
        for x, y in zip(xs / n, ys / n):
            if x0 <= x < x1 and y0 <= y < y1:
                a, b = at(x, y), at(x + 1 / n, y + 1 / n)
                pygame.draw.rect(s, SQUARE, (*a, max(1, b[0] - a[0]), max(1, b[1] - a[1])))
        eng = app.engine
        if eng is not None:
            for i, r in enumerate(app.ids):
                col = pygame.Color(ROBOT_COLOURS[i % 8])
                route = self._route(eng, r)
                if len(route) > 1:
                    pygame.draw.lines(s, col, False, [at(*p) for p in route], 3)
                gx, gy = at(eng.goals[r][0] + 0.5, eng.goals[r][1] + 0.5)
                q = max(4, int(k * 0.3))
                pygame.draw.rect(s, col, (gx - q, gy - q, 2 * q, 2 * q), 2)
            for i, r in enumerate(app.ids):
                c = at(*app.robot_xy(r))
                pygame.draw.circle(s, (255, 255, 255), c, int(k * 0.44) + 1)
                pygame.draw.circle(s, pygame.Color(ROBOT_COLOURS[i % 8]), c, int(k * 0.42))
                self.text(r[1:], self.f_robot, (255, 255, 255), c, "center")
        self._phone(at, k)
        s.set_clip(None)

    def _route(self, eng, r):
        """The rest of the robot's plan, from where it is now."""
        path = (eng.plan_paths or {}).get(r, [])
        rest = path[eng.progress[r] + 1:] if path else []
        return [self.app.robot_xy(r)] + [(x + 0.5, y + 0.5) for x, y in rest]

    def _phone(self, at, k) -> None:
        app, m = self.app, self.app.mapper
        cells = lambda p: ((p[0] - m.origin[0]) / m.params.cell, (p[1] - m.origin[1]) / m.params.cell)
        pts = [at(*cells(p)) for p in app.path]
        if len(pts) > 1:
            pygame.draw.lines(self.surface, (222, 196, 146), False, pts, 2)
        f = app.frame
        c = at(*cells((f.p[0], f.p[2])))
        ahead = f.R[:, 2]
        a = math.atan2(ahead[2], ahead[0])
        view = [c] + [(c[0] + 3.4 * k * math.cos(a + d), c[1] + 3.4 * k * math.sin(a + d)) for d in (-0.45, 0, 0.45)]
        pygame.draw.lines(self.surface, PHONE, True, view, 1)
        pygame.draw.circle(self.surface, (255, 255, 255), c, 8)
        pygame.draw.circle(self.surface, PHONE, c, 6)

    def _legend(self) -> None:
        s, x, y = self.surface, MAP.x, 748
        for label, fill in (("Free floor", FLOOR), ("In the way", SOLID), ("Not seen yet: off limits", UNSEEN)):
            pygame.draw.rect(s, fill, (x, y, 16, 16))
            pygame.draw.rect(s, HATCH, (x, y, 16, 16), 1)
            if fill == SOLID:
                pygame.draw.rect(s, SQUARE, (x + 5, y + 3, 6, 10))
            self.text(label, self.f_small, SUB, (x + 23, y + 2))
            x += 23 + self.f_small.size(label)[0] + 26
        pygame.draw.circle(s, PHONE, (x + 6, y + 8), 6)
        self.text("Phone and where it has been", self.f_small, SUB, (x + 20, y + 2))
        x += 20 + self.f_small.size("Phone and where it has been")[0] + 26
        pygame.draw.rect(s, SUB, (x, y + 1, 14, 14), 2)
        self.text("Robot's goal", self.f_small, SUB, (x + 21, y + 2))
