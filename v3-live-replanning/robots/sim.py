"""Simulated robots, radio and camera around the real engine, map sync and fleet controller.

Only the hardware is made up. The robots run the reference firmware at their own
uneven speeds, the radio delays and loses messages, and the "camera" reports where
robots really are, a little late and a little wrong. `camera="rendered"` renders
frames and runs the whole perception pipeline instead (much slower).
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from engine import deterministic_planner
from engine.live import LiveEngine
from world import BLOCKED, FREE, UNKNOWN, RobotSeen, Snapshot
from world.sync import MapSync

from .firmware import Robot
from .fleet import Fleet
from .links import Radio
from .protocol import new_key

Cell = Tuple[int, int]
RADIUS_MM = 20.0


class Sim:
    def __init__(self, starts: Dict[str, Cell], goals: Dict[str, Cell], rows: int = 8, cols: int = 12, walls=(),
                 radio: Optional[Radio] = None, seed: int = 0, cell_mm: float = 50.0, camera: str = "direct",
                 camera_delay_s: float = 0.08, fps: float = 20.0, dt: float = 0.01, predict: bool = False,
                 camera_noise: float = 2.0):
        self.rng = random.Random(seed)
        self.rows, self.cols, self.cell, self.dt, self.now = rows, cols, cell_mm, dt, 0.0
        self.walls: Set[Cell] = set(walls)                    # boxes really on the table
        self.radio = radio or Radio(seed=seed)
        self.markers = {r: 10 + i for i, r in enumerate(sorted(starts))}
        self.keys = {r: new_key() for r in starts}
        self.robots = {r: Robot(r, self.keys[r], self.centre(c), pace=self.rng.uniform(0.7, 1.15), seed=seed + i)
                       for i, (r, c) in enumerate(sorted(starts.items()))}
        self.goals, self.predict = dict(goals), predict
        self.said: List[str] = []
        self.new_controller()
        self.camera_on, self.table_seen, self.hidden = True, True, set()
        self.hidden_is_floor = False                          # a hidden marker without the usual UNKNOWN around it
        self.camera_delay_s, self.frame_s = camera_delay_s, 1 / fps
        self._film: deque = deque()
        self._next_frame = self._next_tick = 0.0
        self.closest = math.inf                               # smallest gap between two robot bodies, ever (mm)
        self.controller_on = True
        self._look = self._direct if camera == "direct" else self._rendered(camera_noise)

    def new_controller(self) -> None:
        """The program starts, or starts again after a crash. It knows the keys and the goals;
        where the robots are, it has to see."""
        self.engine = LiveEngine(self.rows, self.cols, set(), {}, {}, planner=deterministic_planner(2000), horizon=2,
                                 cut="per-robot")
        for r in sorted(self.robots):
            self.engine.add_absent(r, self.goals[r], speed=6)
        self.sync = MapSync(self.engine, own_markers=self.markers.values(), predict=self.predict)
        self.fleet = Fleet(self.engine, self.keys, self.markers, lambda r, d: self.radio.send("robot", r, d, self.now),
                           cell_mm=self.cell, say=self.said.append)

    def centre(self, c: Cell) -> Tuple[float, float]:
        return (c[0] + 0.5) * self.cell, (c[1] + 0.5) * self.cell

    # --- the camera ----------------------------------------------------------------------------------

    def _direct(self) -> Snapshot:
        s = np.full((self.rows, self.cols), FREE, np.uint8)
        if not self.table_seen:
            return Snapshot(self.now, 0, np.full_like(s, UNKNOWN), healthy=False, note="table pose lost")
        for x, y in self.walls:
            s[y, x] = BLOCKED
        seen, lost = {}, []
        for r, bot in self.robots.items():
            c = (int(bot.x // self.cell), int(bot.y // self.cell))
            if r in self.hidden:
                lost.append(self.markers[r])
                if self.hidden_is_floor:
                    continue
                s[max(c[1] - 1, 0):c[1] + 2, max(c[0] - 1, 0):c[0] + 2] = UNKNOWN
            else:
                seen[self.markers[r]] = RobotSeen(c, (bot.x + self.rng.gauss(0, 1), bot.y + self.rng.gauss(0, 1)))
        return Snapshot(self.now, 0, s, robots=seen, lost_robots=lost)

    def _rendered(self, noise: float) -> Callable[[], Snapshot]:
        from learn.model import FloorModel
        from learn.registry import BASE
        from perception.pipeline import DetectParams, Perception
        from perception.synth import Box, Realism, Renderer, Robot as Drawn, Scene, default_rig
        spec, cam, pose = default_rig()
        rend = Renderer(spec, cam, pose, seed=1, noise=noise, realism=Realism.preset("indoor"))
        per = Perception(spec, cam, DetectParams(lighting="local", robot_shadows=True, edges=True, marker_retry=True,
                                                 learned=True))
        per.set_model(FloorModel.load(BASE))
        ok, why = per.capture_reference([rend.render(Scene()) for _ in range(6)])
        assert ok, why

        def look() -> Snapshot:
            boxes = [Box(x * self.cell + 5, y * self.cell + 5, (x + 1) * self.cell - 5, (y + 1) * self.cell - 5)
                     for x, y in self.walls]
            drawn = [Drawn(self.markers[r], b.x, b.y) for r, b in self.robots.items()]
            cover = () if self.table_seen else (0, 1)
            per.guarded_cells = [c for cells in self.engine.occupied().values() for c in cells]
            self.image = rend.render(Scene(boxes=boxes, robots=drawn, cover_corners=cover))
            self.perception = per
            return per.process(self.image, self.now)
        return look

    # --- time ------------------------------------------------------------------------------------------

    def step(self) -> None:
        self.now += self.dt
        now = self.now
        if self.camera_on and now >= self._next_frame:
            self._next_frame = now + self.frame_s
            self._film.append(self._look())
        for to, r, data in self.radio.arrive(now):
            if to == "robot":
                for reply in self.robots[r].receive(data, now):
                    self.radio.send("controller", r, reply, now)
            elif self.controller_on:
                self.fleet.receive(r, data, now)
        for r, bot in self.robots.items():
            for data in bot.tick(self.dt, now):
                self.radio.send("controller", r, data, now)
        if self.controller_on:
            while self._film and self._film[0].t <= now - self.camera_delay_s:
                snap = self._film.popleft()
                self.sync.apply(snap, now)
                self.fleet.see(snap, now)
            if now >= self._next_tick:
                self._next_tick = now + 0.1
                self.sync.watchdog(now)
                self.engine.tick()
            self.engine.service()
            self.fleet.update(now)
        bots = list(self.robots.values())
        for i, a in enumerate(bots):
            for b in bots[i + 1:]:
                self.closest = min(self.closest, math.hypot(a.x - b.x, a.y - b.y) - 2 * RADIUS_MM)

    def run(self, seconds: float, until: Optional[Callable[[], bool]] = None, each: Optional[Callable] = None) -> bool:
        end = self.now + seconds
        while self.now < end:
            self.step()
            if each:
                each()
            if until and until():
                return True
        return until is None

    @property
    def arrived(self) -> bool:
        """In the real world, not just on paper."""
        return self.engine.arrived and all(
            math.dist((b.x, b.y), self.centre(self.goals[r])) < 6 for r, b in self.robots.items())

    def moving(self) -> List[str]:
        return [r for r, b in self.robots.items() if b.state == "moving"]


def random_sim(n: int, seed: int, boxes: int = 6, **kw) -> Sim:
    from planner.grid import Grid, free_regions
    rng = random.Random(seed)
    while True:
        walls = {(rng.randrange(12), rng.randrange(8)) for _ in range(boxes)}
        area = sorted(max(free_regions(Grid(8, 12, walls)), key=len))
        if len(area) >= 60:
            break
    cells = rng.sample(area, 2 * n)
    ids = [f"R{i + 1}" for i in range(n)]
    return Sim(dict(zip(ids, cells[:n])), dict(zip(ids, cells[n:])), walls=walls, seed=seed, **kw)
