"""Draw the simulator in v2's "facility floor plan" style (M3).

`Renderer(scale=1)` draws the live window; `scale=2` draws at double size and
smooths it down, which is slower but looks better in recordings. The grid and
walls are cached and redrawn only when the walls change.
"""
from __future__ import annotations

import pygame
import pygame.gfxdraw

from .app import SimApp

W, H = 1280, 780
PAGE, PANEL, LINE = (246, 247, 249), (255, 255, 255), (227, 230, 234)
INK, SUB, GRIDC, BORDER = (31, 35, 40), (89, 99, 110), (233, 236, 239), (201, 206, 212)
WALL, WALL_EDGE, HATCH = (243, 244, 246), (140, 148, 158), (188, 194, 201)
PERSON, PERSON_CELL = (75, 85, 99), (226, 229, 233)
HEADING = (196, 150, 72)                                   # where the person is heading: muted amber, more solid = sooner
CHIP_STRONG, CHIP_STRONG_EDGE = (238, 241, 244), (200, 205, 211)
# v2's robot colours, checked for colour-blind separation and contrast on white.
ROBOT_COLOURS = ["#2563b8", "#d0611a", "#0a9384", "#b07f0a", "#8645b8", "#3f8f22", "#5a4fd0", "#c03a32"]
TOP, PANEL_W, MARGIN, LEGEND_H = 66, 300, 28, 92


class Renderer:
    def __init__(self, app: SimApp, scale: int = 1):
        self.app = app
        self.k = scale
        pygame.font.init()
        f = lambda size, bold=False: pygame.font.SysFont("DejaVu Sans", size * scale, bold=bold)
        self.f_title, self.f_body, self.f_small = f(17, True), f(13), f(11)
        self.f_bold, self.f_robot = f(13, True), f(11, True)
        self.colour = {}
        self._bg = None
        self._bg_key = None
        self.layout()

    # --- geometry -----------------------------------------------------------------------

    def layout(self) -> None:
        st = self.app.settings
        avail_w = W - 2 * MARGIN - PANEL_W - 32
        avail_h = H - TOP - 2 * 18 - LEGEND_H
        self.cell = max(12, min(40, avail_w // st.cols, avail_h // st.rows))
        self.gx, self.gy = MARGIN, TOP + 18
        self.gw, self.gh = st.cols * self.cell, st.rows * self.cell
        self.colour = {r: pygame.Color(ROBOT_COLOURS[i % len(ROBOT_COLOURS)]) for i, r in enumerate(self.app.ids)}
        self._bg_key = None
        self._chrome_key = None
        self._surface = pygame.Surface((W * self.k, H * self.k))           # reused every frame
        self._layer = pygame.Surface((W * self.k, H * self.k), pygame.SRCALPHA)

    def chrome(self):
        """Page, cards and legend: everything that only changes with the hint line. Cached."""
        if self._chrome_key != self.app.notice:
            k = self.k
            c = pygame.Surface((W * k, H * k))
            c.fill(PAGE)
            card = pygame.Rect(self.px(self.gx - 12), self.px(self.gy - 12), self.px(self.gw + 24),
                               self.px(self.gh + 24 + LEGEND_H - 10))
            pygame.draw.rect(c, PANEL, card, border_radius=self.px(8))
            pygame.draw.rect(c, LINE, card, k, border_radius=self.px(8))
            self.legend(c)
            self._chrome, self._chrome_key = c, self.app.notice
        return self._chrome

    def px(self, v: float) -> int:
        return int(round(v * self.k))

    def centre(self, x: float, y: float):
        return (self.px(self.gx + x * self.cell + self.cell / 2), self.px(self.gy + y * self.cell + self.cell / 2))

    def cell_rect(self, x: int, y: int) -> pygame.Rect:
        return pygame.Rect(self.px(self.gx + x * self.cell), self.px(self.gy + y * self.cell),
                           self.px(self.cell), self.px(self.cell))

    def cell_at(self, mx: int, my: int):
        """The grid cell under a window position (unscaled pixels), or None."""
        x, y = (mx - self.gx) // self.cell, (my - self.gy) // self.cell
        st = self.app.settings
        return (int(x), int(y)) if 0 <= x < st.cols and 0 <= y < st.rows else None

    # --- primitives -----------------------------------------------------------------------

    def text(self, s, msg, font, colour, xy, anchor="topleft"):
        img = font.render(msg, True, colour)
        r = img.get_rect(**{anchor: (self.px(xy[0]), self.px(xy[1]))})
        s.blit(img, r)
        return r

    @staticmethod
    def disc(s, colour, centre, r):
        pygame.gfxdraw.filled_circle(s, centre[0], centre[1], r, colour)
        pygame.gfxdraw.aacircle(s, centre[0], centre[1], r, colour)

    @staticmethod
    def polyline(s, colour, pts, w):
        if len(pts) < 2:
            return
        pygame.draw.lines(s, colour, False, pts, w)
        for p in pts:
            pygame.draw.circle(s, colour, p, w // 2)

    def hatch(self, s, r, step):
        clip = s.get_clip()
        s.set_clip(r)
        for d in range(-r.w, r.w, self.px(step)):
            pygame.draw.line(s, HATCH, (r.left + d, r.bottom), (r.left + d + r.w, r.top), self.k)
        s.set_clip(clip)

    def wall(self, s, x, y):
        r = self.cell_rect(x, y)
        pygame.draw.rect(s, WALL, r)
        self.hatch(s, r, 7)
        pygame.draw.rect(s, WALL_EDGE, r, self.k)

    def dashed_box(self, s, r, colour, dash=3, gap=6):
        for i in range(0, r.w, self.px(gap)):
            for a, b in (((r.left + i, r.top), (min(r.left + i + self.px(dash), r.right), r.top)),
                         ((r.left + i, r.bottom), (min(r.left + i + self.px(dash), r.right), r.bottom)),
                         ((r.left, r.top + i), (r.left, min(r.top + i + self.px(dash), r.bottom))),
                         ((r.right, r.top + i), (r.right, min(r.top + i + self.px(dash), r.bottom)))):
                pygame.draw.line(s, colour, a, b, self.px(2))

    def chip(self, s, x, label, value, strong=False, y=18):
        w1, w2 = self.f_small.size(label)[0] / self.k, self.f_bold.size(value)[0] / self.k
        w = w1 + w2 + 26
        r = pygame.Rect(self.px(x - w), self.px(y), self.px(w), self.px(30))
        pygame.draw.rect(s, CHIP_STRONG if strong else PANEL, r, border_radius=self.px(15))
        pygame.draw.rect(s, CHIP_STRONG_EDGE if strong else LINE, r, self.k, border_radius=self.px(15))
        self.text(s, label, self.f_small, SUB, (x - w + 10, y + 9))
        self.text(s, value, self.f_bold, INK, (x - w + 14 + w1, y + 7))
        return x - w - 8

    def person_icon(self, s, centre, size=1.0):
        cx, cy = centre
        self.disc(s, PERSON, (cx, cy - self.px(9 * size)), self.px(6 * size))
        body = pygame.Rect(0, 0, self.px(18 * size), self.px(15 * size))
        body.midtop = (cx, cy - self.px(1 * size))
        pygame.draw.rect(s, PERSON, body, border_radius=self.px(7 * size))

    # --- the frame -----------------------------------------------------------------------

    def background(self):
        eng = self.app.engine
        key = (frozenset(eng.walls), self.app.settings.rows, self.app.settings.cols)
        if key != self._bg_key:
            bg = pygame.Surface((self.px(self.gw) + 1, self.px(self.gh) + 1))
            bg.fill(PANEL)
            off = pygame.Surface((W * self.k, H * self.k))      # draw in window coordinates, then cut out
            off.fill(PANEL)
            st = self.app.settings
            for i in range(st.cols + 1):
                x = self.px(self.gx + i * self.cell)
                pygame.draw.line(off, GRIDC, (x, self.px(self.gy)), (x, self.px(self.gy + self.gh)), self.k)
            for j in range(st.rows + 1):
                y = self.px(self.gy + j * self.cell)
                pygame.draw.line(off, GRIDC, (self.px(self.gx), y), (self.px(self.gx + self.gw), y), self.k)
            for (x, y) in eng.walls:
                self.wall(off, x, y)
            pygame.draw.rect(off, BORDER, (self.px(self.gx), self.px(self.gy), self.px(self.gw), self.px(self.gh)), self.k)
            bg.blit(off, (0, 0), pygame.Rect(self.px(self.gx), self.px(self.gy), bg.get_width(), bg.get_height()))
            self._bg, self._bg_key = bg, key
        return self._bg

    def frame(self, cursor=None) -> pygame.Surface:
        """Draw the whole window. `cursor` (cell coordinates) draws a pointer, for recordings."""
        app, eng, k = self.app, self.app.engine, self.k
        s = self._surface
        s.blit(self.chrome(), (0, 0))
        self.top_bar(s)
        s.blit(self.background(), (self.px(self.gx), self.px(self.gy)))

        for c in app.changed:
            r = self.cell_rect(*c).inflate(-self.px(3), -self.px(3))
            if c in eng.walls:
                pygame.draw.rect(s, INK, r, self.px(2.5), border_radius=self.px(3))
            else:
                self.dashed_box(s, r, INK)
        if app.person:
            for c in app.person.cells():
                pygame.draw.rect(s, PERSON_CELL, self.cell_rect(*c).inflate(-self.px(2), -self.px(2)), border_radius=self.px(4))

        layer = self._layer
        layer.fill((0, 0, 0, 0))
        for c, windows in eng.forecast.items():            # where the person is heading; sooner is stronger
            if c not in eng.walls and c not in eng.passing:
                soon = max(0.0, 1.0 - max(0, min(a for a, _ in windows) - eng.tick_no) / 15)
                pygame.draw.rect(layer, HEADING + (int(30 + 80 * soon),),
                                 self.cell_rect(*c).inflate(-self.px(2), -self.px(2)), border_radius=self.px(4))
        here = {r: app.robot_xy(r) for r in app.ids}
        for r in app.ids:
            c = self.colour[r]
            hp = self.centre(*here[r])
            trail = [self.centre(*q) for q in app.trails[r]] + [hp]
            self.polyline(layer, (c.r, c.g, c.b, 70), trail, self.px(3))
            if r in app.ghosts:
                route, left = app.ghosts[r]
                pts = [self.centre(*q) for q in route]
                alpha = int(150 * min(1.0, left / 1.6))
                for i in range(0, len(pts) - 1, 2):
                    pygame.draw.line(layer, (c.r, c.g, c.b, alpha), pts[i], pts[i + 1], self.px(2))
        s.blit(layer, (0, 0))
        for r in app.ids:
            c = self.colour[r]
            ahead = app.route_ahead(r)
            pts = [self.centre(*here[r])] + [self.centre(*q) for q in ahead[1:]]
            self.polyline(s, c, pts, self.px(3))
        for r in app.ids:
            c = self.colour[r]
            goal = eng.temp_goals.get(r, eng.goals[r])
            g = pygame.Rect(0, 0, self.px(self.cell * 0.65), self.px(self.cell * 0.65))
            g.center = self.centre(*goal)
            tint = pygame.Surface(g.size, pygame.SRCALPHA)
            tint.fill((c.r, c.g, c.b, 40))
            s.blit(tint, g)
            if r in eng.temp_goals:
                self.dashed_box(s, g, c, dash=3, gap=5)
            else:
                pygame.draw.rect(s, c, g, self.px(2))
        pxy = app.person_xy()
        if pxy:
            self.person_icon(s, self.centre(*pxy), size=self.cell / 40)
        held = set(app.last_report.held) if app.last_report else set()
        radius = self.cell * 0.42
        for r in app.ids:
            c = self.colour[r]
            hp = self.centre(*here[r])
            if r in held:
                for d in (0, 1):
                    pygame.gfxdraw.aacircle(s, hp[0], hp[1], self.px(radius + 4) - d, INK)
            self.disc(s, PANEL, hp, self.px(radius + 2))
            self.disc(s, c, hp, self.px(radius))
            if self.cell >= 28:
                img = self.f_robot.render(r, True, PANEL)
                s.blit(img, img.get_rect(center=(hp[0], hp[1] + k)))
        if app.drag and app.drag[0] in ("robot", "goal") and app.hover:
            r = app.drag[1]
            c = self.colour[r]
            hp = self.centre(*app.hover)
            if app.drag[0] == "robot":
                pygame.gfxdraw.aacircle(s, hp[0], hp[1], self.px(radius), c)
            else:
                g = pygame.Rect(0, 0, self.px(self.cell * 0.65), self.px(self.cell * 0.65))
                g.center = hp
                self.dashed_box(s, g, c)
        self.side_panel(s)
        if cursor is not None:
            self.pointer(s, self.centre(*cursor))
        return s if k == 1 else pygame.transform.smoothscale(s, (W, H))

    def top_bar(self, s):
        app, eng, k = self.app, self.app.engine, self.k
        pygame.draw.rect(s, PANEL, (0, 0, W * k, self.px(TOP)))
        pygame.draw.line(s, LINE, (0, self.px(TOP)), (W * k, self.px(TOP)), k)
        self.text(s, "Live replanning", self.f_title, INK, (28, 14))
        self.text(s, "v3 simulator", self.f_small, SUB, (28, 40))
        res = eng.last_result
        state = app.state()
        x = W - 24
        x = self.chip(s, x, "Step", str(eng.tick_no))
        conflicts = str(res.conflicts_resolved) if res is not None and res.planner == "CBS" else "–"
        x = self.chip(s, x, "Conflicts resolved", conflicts)
        x = self.chip(s, x, "Last replan", f"{res.elapsed_ms:.0f} ms" if res is not None else "–")
        x = self.chip(s, x, "Plan", f"v{eng.plan_version}")
        planner = (res.planner if res is not None else "–") if eng.plan_paths is not None else "hold"
        x = self.chip(s, x, "Planner", planner, strong=planner == "hold")
        self.chip(s, x, "State", state, strong=state in ("Holding", "Planning", "Paused"))

    def legend(self, s):
        k = self.k
        items = [("robot", "Robot"), ("held", "Holding"), ("goal", "Goal"), ("temp", "Goal blocked: waiting spot"),
                 ("ahead", "Route ahead"), ("done", "Route travelled"), ("old", "Previous route"), None,
                 ("wall", "Wall"), ("new", "Just drawn"), ("erased", "Just erased"), ("person", "Person"), ("heading", "Heading there")]
        lx, ly = self.gx, self.gy + self.gh + 20
        for it in items:
            if it is None:
                lx, ly = self.gx, ly + 24
                continue
            kind, label = it
            cx, cy = self.px(lx + 8), self.px(ly + 9)
            if kind == "robot":
                self.disc(s, SUB, (cx, cy), self.px(8))
            elif kind == "held":
                self.disc(s, SUB, (cx, cy), self.px(7))
                pygame.gfxdraw.aacircle(s, cx, cy, self.px(10), INK)
            elif kind == "goal":
                pygame.draw.rect(s, SUB, (cx - self.px(7), cy - self.px(7), self.px(14), self.px(14)), self.px(2))
            elif kind == "temp":
                self.dashed_box(s, pygame.Rect(cx - self.px(7), cy - self.px(7), self.px(14), self.px(14)), SUB, 2, 4)
            elif kind in ("ahead", "done"):
                pygame.draw.line(s, SUB if kind == "ahead" else (200, 205, 211), (cx - self.px(9), cy), (cx + self.px(9), cy), self.px(3))
            elif kind == "old":
                for d in (-9, -1, 7):
                    pygame.draw.line(s, (160, 168, 176), (cx + self.px(d), cy), (cx + self.px(d + 4), cy), self.px(2))
            elif kind == "wall":
                r = pygame.Rect(cx - self.px(8), cy - self.px(8), self.px(16), self.px(16))
                pygame.draw.rect(s, WALL, r)
                self.hatch(s, r, 5)
                pygame.draw.rect(s, WALL_EDGE, r, k)
            elif kind == "new":
                pygame.draw.rect(s, INK, (cx - self.px(8), cy - self.px(8), self.px(16), self.px(16)), self.px(2), border_radius=self.px(2))
            elif kind == "erased":
                self.dashed_box(s, pygame.Rect(cx - self.px(8), cy - self.px(8), self.px(16), self.px(16)), INK, 2, 5)
            elif kind == "person":
                pygame.draw.rect(s, PERSON_CELL, (cx - self.px(9), cy - self.px(9), self.px(18), self.px(18)), border_radius=self.px(3))
                self.person_icon(s, (cx, cy + self.px(2)), size=0.5)
            elif kind == "heading":
                box = pygame.Surface((self.px(18), self.px(18)), pygame.SRCALPHA)
                pygame.draw.rect(box, HEADING + (85,), box.get_rect(), border_radius=self.px(3))
                s.blit(box, (cx - self.px(9), cy - self.px(9)))
            r = self.text(s, label, self.f_small, INK, (lx + 22, ly + 2))
            lx = r.right / k + 18
        hint = ("Left-drag: draw walls  ·  Right-drag: erase  ·  Drag a robot or goal to move it  ·  "
                "Space: pause  ·  P: person  ·  R: restart  ·  N: new layout  ·  K: cut mode  ·  E: eager  ·  F: predict")
        self.text(s, self.app.notice or hint, self.f_small, INK if self.app.notice else SUB, (self.gx, ly + 28))

    def side_panel(self, s):
        app, eng, k = self.app, self.app.engine, self.k
        rx = self.gx + self.gw + 32
        rw = W - rx - 24
        panel = pygame.Rect(self.px(rx), self.px(self.gy - 12), self.px(rw), self.px(self.gh + 24 + LEGEND_H - 10))
        pygame.draw.rect(s, PANEL, panel, border_radius=self.px(8))
        pygame.draw.rect(s, LINE, panel, k, border_radius=self.px(8))
        y = self.gy + 4
        self.text(s, "ROBOTS", self.f_small, SUB, (rx + 18, y))
        y += 24
        strong = ("Holding", "Rerouted", "Goal blocked")
        for r in app.ids:
            left = max(0, len(app.route_ahead(r)) - 1)
            self.disc(s, self.colour[r], (self.px(rx + 26), self.px(y + 9)), self.px(7))
            self.text(s, r, self.f_bold, INK, (rx + 42, y))
            st = app.robot_status(r)
            self.text(s, st, self.f_bold if st in strong else self.f_body, INK if st in strong else SUB, (rx + 86, y))
            self.text(s, f"{left} steps left" if left else "", self.f_small, SUB, (rx + rw - 18, y + 2), anchor="topright")
            y += 27
            if y > self.gy + self.gh * 0.55:
                break
        y += 10
        pygame.draw.line(s, LINE, (self.px(rx + 18), self.px(y)), (self.px(rx + rw - 18), self.px(y)), k)
        y += 16
        self.text(s, "EVENTS", self.f_small, SUB, (rx + 18, y))
        y += 24
        bottom = self.gy + self.gh + LEGEND_H - 30
        for line in list(app.log)[::-1]:
            if y + (44 if line.detail else 26) > bottom:
                break
            self.text(s, f"{line.tick:>3}", self.f_bold, SUB, (rx + 18, y))
            self.text(s, line.text, self.f_body, INK, (rx + 54, y))
            if line.detail:
                self.text(s, line.detail, self.f_small, SUB, (rx + 54, y + 18))
                y += 18
            y += 26

    def pointer(self, s, centre):
        k = self.k
        cx, cy = centre[0] + self.px(8), centre[1] + self.px(8)
        pts = [(cx, cy), (cx, cy + self.px(18)), (cx + self.px(5), cy + self.px(13)), (cx + self.px(9), cy + self.px(21)),
               (cx + self.px(12), cy + self.px(19)), (cx + self.px(8), cy + self.px(12)), (cx + self.px(14), cy + self.px(12))]
        pygame.draw.polygon(s, (255, 255, 255), pts)
        pygame.draw.polygon(s, INK, pts, k)
