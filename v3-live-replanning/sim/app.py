"""The v3 simulator's state and controls, without any drawing (M3).

`SimApp` owns a `LiveEngine`, advances it at a fixed tick rate, turns mouse and
keyboard input into engine events, and keeps what the screen needs (trails,
previous routes, an event log). `sim/draw.py` draws it; `scripts/simulator.py`
runs the window. Tests drive it headless with synthetic events.

Controls: left-drag draws walls, right-drag erases them, dragging a robot or a
goal moves it, Space pauses, S steps once while paused, P starts or stops the
person, R restarts, N makes a new layout. K, E and F switch the commit cut, eager
planning and prediction.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, FrozenSet, List, Optional, Set, Tuple

from engine import LiveEngine, deterministic_planner
from engine.executor import next_move
from planner import Grid, make_grid
from planner.grid import free_regions

from world.tracks import Tracker, grow, in_ticks

from .person import ScriptedPerson

Cell = Tuple[int, int]


@dataclass
class LogLine:
    tick: int
    text: str
    detail: str = ""


@dataclass
class Settings:
    rows: int = 14
    cols: int = 22
    robots: int = 6
    density: float = 0.10
    seed: int = 6
    tick_s: float = 0.1             # one engine tick; a move takes `speed` ticks
    speeds: Tuple[int, int] = (2, 4)
    budget_s: float = 0.1           # planner budget per job
    horizon: int = 2                # moves each robot commits to while the planner works
    cut: str = "per-robot"          # "per-robot" or "shared" commit cut (engine/live.py); K switches it
    eager: bool = True              # plan between ticks too (engine.service()); E switches it
    person: bool = False
    person_step_ticks: int = 4
    predict: bool = True            # plan around where the person is heading (world/tracks.py); F switches it
    person_margin: int = 0          # cells around the person that robots don't enter
    walls: Optional[FrozenSet[Cell]] = None   # a fixed map (e.g. from a floor-plan image) instead of a random one


class SimApp:
    def __init__(self, settings: Optional[Settings] = None, planner=None):
        self.settings = settings or Settings()
        self._planner_given = planner
        self.paused = False
        self.reset(self.settings.seed)

    # --- set-up ---------------------------------------------------------------------

    def reset(self, seed: int) -> None:
        st = self.settings
        st.seed = seed
        if st.walls is not None:
            grid = Grid(st.rows, st.cols, set(st.walls))
            area = sorted(max(free_regions(grid), key=len, default=set()))   # robots only where they can all meet
        else:
            grid = make_grid(st.rows, st.cols, st.density, seed)
            area = grid.free_cells()
        rng = random.Random(seed)
        if len(area) < 2 * st.robots:
            raise ValueError(f"only {len(area)} connected free cells for {st.robots} robots and their goals")
        cells = rng.sample(area, 2 * st.robots)
        self.ids = [f"A{i + 1}" for i in range(st.robots)]
        planner = self._planner_given or deterministic_planner(2000)
        self.engine = LiveEngine(st.rows, st.cols, set(grid.blocked), dict(zip(self.ids, cells[:st.robots])),
                                 dict(zip(self.ids, cells[st.robots:])), planner=planner,
                                 speeds={r: rng.randint(*st.speeds) for r in self.ids}, horizon=st.horizon,
                                 cut=st.cut)
        self.acc = 0.0
        self.trails: Dict[str, Deque[Cell]] = {r: deque([self.engine.pos[r]], maxlen=60) for r in self.ids}
        self.ghosts: Dict[str, Tuple[List[Cell], float]] = {}     # previous routes, fading out
        self.changed: Dict[Cell, float] = {}                      # recently drawn or erased cells
        self.log: Deque[LogLine] = deque(maxlen=9)
        self.notice = ""
        self.drag: Optional[Tuple[str, Optional[str]]] = None       # ("walls"|"erase"|"robot"|"goal", robot)
        self.hover: Optional[Cell] = None
        self.person: Optional[ScriptedPerson] = None
        self.tracker = Tracker(st.rows, st.cols)
        self.forecast: List[Tuple[Cell, int, int]] = []            # as last given to the engine, for drawing
        self.last_report = None
        self.rerouted: Set[str] = set()
        self._walls_added: List[Cell] = []
        self._walls_removed: List[Cell] = []
        if st.person:
            self.toggle_person()
        self.say("Started", f"{st.robots} robots, seed {seed}")

    def _log_drawing(self) -> None:
        """One log line per drag, not per tick."""
        for cells, text in ((self._walls_added, "Wall drawn"), (self._walls_removed, "Wall erased")):
            if cells:
                self.say(text, f"{len(cells)} cell{'s' * (len(cells) > 1)}")
                cells.clear()

    def say(self, text: str, detail: str = "") -> None:
        self.log.append(LogLine(self.engine.tick_no, text, detail))

    # --- time ---------------------------------------------------------------------

    @property
    def phase(self) -> float:
        """Fraction of the current tick that has passed, for smooth drawing."""
        return 0.0 if self.paused else min(1.0, self.acc / self.settings.tick_s)

    def update(self, dt: float) -> int:
        """Advance by `dt` seconds of wall-clock time. Returns the number of ticks run."""
        for c in list(self.changed):
            self.changed[c] -= dt
            if self.changed[c] <= 0:
                del self.changed[c]
        for r in list(self.ghosts):
            route, left = self.ghosts[r]
            if left - dt <= 0:
                del self.ghosts[r]
            else:
                self.ghosts[r] = (route, left - dt)
        if self.paused:
            return 0
        self.service()
        self.acc += dt
        n = 0
        while self.acc >= self.settings.tick_s and n < 5:      # never more than 5 catch-up ticks per frame
            self.acc -= self.settings.tick_s
            self.step()
            n += 1
        if n == 5:
            self.acc = 0.0
        return n

    def service(self) -> None:
        """Eager mode: let the engine plan between ticks (a result is used the frame it lands)."""
        if not self.settings.eager:
            return
        before = {r: self.route_ahead(r) for r in self.ids}
        version = self.engine.plan_version
        if self.engine.service() and self.engine.plan_version != version:
            self._note_plan(before, version)

    def step(self) -> None:
        """One engine tick, plus the person and the bookkeeping for the screen."""
        eng = self.engine
        if self.drag is None:
            self._log_drawing()
        if self.person:
            busy = set(eng.pos.values()) | {m[2] for m in eng.moving.values()}
            self.person.tick(eng.walls, lambda c: c in busy, set(eng.pos.values()))
            self._sense_person()
        before = {r: self.route_ahead(r) for r in self.ids}
        version = eng.plan_version
        moved = len(eng.moved_robots)
        rep = eng.tick()
        self.last_report = rep
        for _, r, cell in eng.moved_robots[moved:]:
            self.trails[r] = deque([cell], maxlen=60)
            self.say(f"Robot moved · {r}", f"to {cell[0]},{cell[1]}")
            self.notice = ""
        for r in self.ids:
            if self.trails[r][-1] != eng.pos[r]:
                self.trails[r].append(eng.pos[r])
        if eng.plan_version != version:
            self._note_plan(before, version)
        elif rep.status == "no plan" and (len(self.log) == 0 or self.log[-1].text != "No plan"):
            self.say("No plan", "robots wait: " + (rep.message or "")[:40])
        if eng.arrived and (not self.log or self.log[-1].text != "All robots arrived"):
            self.say("All robots arrived")

    def _sense_person(self) -> None:
        """Tell the engine where the person is and, with `predict`, where they are heading.

        The tracker gets only the cells the person is in, as from a camera; it doesn't
        know the script.
        """
        st, eng, cells = self.settings, self.engine, self.person.cells()
        self.tracker.update(cells, eng.tick_no * st.tick_s)
        self.forecast = []
        if st.predict:
            fc = self.tracker.forecast(eng.walls)
            moving, self.forecast = in_ticks(fc, st.tick_s, st.person_margin)
            eng.set_obstacles(grow(cells - fc.moving, st.person_margin) - eng.walls, moving - eng.walls, self.forecast)
        else:
            eng.set_obstacles(grow(cells, st.person_margin) - eng.walls)

    def switch_predict(self) -> None:
        st = self.settings
        st.predict = not st.predict
        self.say(f"Prediction {'on' if st.predict else 'off'}",
                 "robots plan around where the person is heading" if st.predict
                 else "robots only know where the person is now")

    def _note_plan(self, before, version) -> None:
        res = self.engine.last_result
        changed = {r for r in self.ids if before[r] and self.route_ahead(r)
                   and set(before[r]) != set(self.route_ahead(r))}
        for r in changed:
            self.ghosts[r] = (before[r], 1.6)
        self.rerouted = changed
        if version > 0:
            self.say(f"Replanned · {res.planner}", f"{res.elapsed_ms:.0f} ms · {len(changed)} rerouted")
        else:
            self.say(f"Planned · {res.planner}", f"{res.elapsed_ms:.0f} ms")

    def switch_cut(self) -> None:
        st = self.settings
        st.cut = "shared" if st.cut == "per-robot" else "per-robot"
        self.engine.cut_mode = st.cut
        self.say(f"Cut: {st.cut}", "per-robot: robots the change misses keep going" if st.cut == "per-robot"
                 else "shared: one cut step for all robots")

    def switch_eager(self) -> None:
        st = self.settings
        st.eager = not st.eager
        self.say(f"Eager planning {'on' if st.eager else 'off'}",
                 "plans used the frame they land" if st.eager else "plans used on ticks only")

    # --- input ---------------------------------------------------------------------

    def robot_at(self, cell: Cell) -> Optional[str]:
        for r in self.ids:
            if self.engine.pos[r] == cell:
                return r
        return None

    def goal_at(self, cell: Cell) -> Optional[str]:
        for r, g in self.engine.goals.items():
            if g == cell:
                return r
        return None

    def press(self, cell: Optional[Cell], button: int) -> None:
        """Mouse button down on `cell` (None: outside the grid). 1 = left, 3 = right."""
        self.notice = ""
        if cell is None:
            return
        if button == 3:
            self.drag = ("erase", None)
            self._erase(cell)
            return
        robot, goal = self.robot_at(cell), self.goal_at(cell)
        if robot is not None:
            self.drag = ("robot", robot)
        elif goal is not None:
            self.drag = ("goal", goal)
        else:
            self.drag = ("walls", None)
            self._draw(cell)

    def motion(self, cell: Optional[Cell]) -> None:
        self.hover = cell
        if cell is None or self.drag is None:
            return
        if self.drag[0] == "walls":
            self._draw(cell)
        elif self.drag[0] == "erase":
            self._erase(cell)

    def release(self, cell: Optional[Cell]) -> None:
        drag, self.drag = self.drag, None
        self._log_drawing()
        if drag is None or cell is None:
            return
        kind, robot = drag
        if kind == "robot" and cell != self.engine.pos[robot]:
            done = len(self.engine.moved_robots)
            if not self.engine.move_robot(robot, cell):
                self.notice = f"Can't put {robot} on a wall"
            elif len(self.engine.moved_robots) == done:
                self.notice = f"{robot} will be moved when it finishes its current step"
        elif kind == "goal" and cell != self.engine.goals[robot]:
            if self.engine.set_goal(robot, cell):
                self.say(f"Goal moved · {robot}", f"to {cell[0]},{cell[1]}")
            else:
                self.notice = "Goals can't go on a wall or another robot's goal"

    def key(self, name: str) -> None:
        if name == "space":
            self.paused = not self.paused
        elif name == "s" and self.paused:
            self.step()
        elif name == "p":
            self.toggle_person()
        elif name == "r":
            self.reset(self.settings.seed)
        elif name == "n":
            self.reset(self.settings.seed + 1)
        elif name == "k":
            self.switch_cut()
        elif name == "e":
            self.switch_eager()
        elif name == "f":
            self.switch_predict()

    def toggle_person(self) -> None:
        if self.person:
            self.person = None
            self.forecast = []
            self.tracker = Tracker(self.settings.rows, self.settings.cols)
            self.engine.set_obstacles([])
            self.say("Person left")
            return
        st = self.settings
        row = st.rows // 2
        ends = [(0, row), (st.cols - 1, row)]
        free = lambda c: c not in self.engine.walls and c not in self.engine.pos.values()
        for i, (x, y) in enumerate(ends):                       # nearest free cell to each end of the middle row
            cands = sorted((c for c in ((x2, y2) for x2 in range(st.cols) for y2 in range(st.rows)) if free(c)),
                           key=lambda c: (abs(c[0] - x) + abs(c[1] - y), c))
            ends[i] = cands[0]
        self.person = ScriptedPerson(st.rows, st.cols, tuple(ends), st.person_step_ticks)
        self.say("Person walking", "robots plan around where they're heading" if st.predict
                 else "robots treat their cell as blocked")

    def _draw(self, cell: Cell) -> None:
        if self.person and cell in self.person.cells():
            return
        added = self.engine.add_walls([cell])
        for c in added:
            self.changed[c] = 1.6
        self._walls_added += added

    def _erase(self, cell: Cell) -> None:
        removed = self.engine.remove_walls([cell])
        for c in removed:
            self.changed[c] = 1.6
        self._walls_removed += removed

    # --- what the screen shows ---------------------------------------------------------------

    def route_ahead(self, r: str) -> List[Cell]:
        """Cells still to visit, from the robot's current cell, without repeats from waits."""
        eng = self.engine
        if eng.plan_paths is None:
            return []
        p = eng.plan_paths[r]
        out = [eng.pos[r]]
        for c in p[eng.progress[r]:]:
            if c != out[-1]:
                out.append(c)
        return out

    def robot_xy(self, r: str) -> Tuple[float, float]:
        """Where to draw the robot, between cells while it moves."""
        eng = self.engine
        x, y = eng.pos[r]
        if r not in eng.moving:
            return float(x), float(y)
        k, left, to = eng.moving[r]
        s = eng.speeds[r]
        f = min(1.0, (s - left + self.phase) / s)
        return x + (to[0] - x) * f, y + (to[1] - y) * f

    def person_xy(self) -> Optional[Tuple[float, float]]:
        if not self.person:
            return None
        x, y = self.person.cell
        if not self.person.next:
            return float(x), float(y)
        f = self.person.fraction(self.phase)
        return x + (self.person.next[0] - x) * f, y + (self.person.next[1] - y) * f

    def robot_status(self, r: str) -> str:
        eng, rep = self.engine, self.last_report
        if r in eng.temp_goals:
            return "Goal blocked"
        if r in eng.moving:
            return "Rerouted" if r in self.rerouted else "Moving"
        if rep is not None and r in rep.held:
            return "Holding"
        if eng.pos[r] == eng.goals[r] and (eng.plan_paths is None or next_move(eng.plan_paths[r], eng.progress[r]) is None):
            return "Arrived"
        if rep is not None and r in rep.waiting:
            return "Waiting"
        return "Ready"

    def state(self) -> str:
        eng, rep = self.engine, self.last_report
        if self.paused:
            return "Paused"
        if eng.arrived:
            return "Arrived"
        if rep is not None and rep.status in ("planning", "no plan", "rejected"):
            return "Planning" if rep.status == "planning" else "Holding"
        if rep is not None and rep.held:
            return "Holding"
        return "Running"
