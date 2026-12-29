"""The replanning engine, synchronous version (M2a).

Each call to `tick()` is one time step of a simulated clock: the engine updates
goals, decides whether the current plan can be kept, replans if not, and moves
every robot one step through a safety shield. Nothing here reads the wall clock
except the planner's own time budget, so with a node-limited planner
(`deterministic_planner`) a run is fully reproducible.

Rules (see PLAN.md, "Replanning rules" and "Execution"):
- Plan stability: a plan that is still valid on the new map is kept. After a
  wall is removed, the engine replans only if the robots' total remaining steps
  could drop by at least `stability_gain`, and switches only if they really do.
- Temporary goals: a robot whose goal is cut off gets the nearest free cell that
  is not another robot's goal and not in a narrow corridor. When its goal becomes
  reachable again, it gets it back.
- Every plan is validated (engine/validate.py) before robots follow it. A plan
  that fails validation is rejected and robots hold.
- No plan: robots hold. A paused LaCAM search is kept and continued on the next
  tick while nothing changes.
- Shield: a robot whose next cell is blocked, or that is stalled (`delay`),
  holds, and so does every robot about to enter the cell of a held robot.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from planner import Agent, Grid, LaCAM, PlanResult, distances_to, plan

from .validate import plan_problems, step_problems

Cell = Tuple[int, int]
Planner = Callable[[Grid, Sequence[Agent], Optional[LaCAM]], Tuple[PlanResult, Optional[LaCAM]]]


def default_planner(budget_s: float = 0.1) -> Planner:
    """The real-time chain: LaCAM, then CBS to improve, within `budget_s` of wall-clock time."""
    return lambda grid, agents, lacam: plan(grid, agents, budget_s, lacam)


def deterministic_planner(max_nodes: int = 2000) -> Planner:
    """The same chain, limited by search nodes instead of time, for reproducible tests."""
    return lambda grid, agents, lacam: plan(grid, agents, 3600.0, lacam, max_nodes=max_nodes)


@dataclass
class StepReport:
    tick: int
    moved: List[str]
    held: List[str]
    replanned: bool
    planner: str                 # who produced the plan being followed, or "" if none
    status: str                  # "following" | "kept" | "replanned" | "planning" | "no plan" | "rejected" | "arrived"
    message: str = ""
    plan_version: int = 0
    waiting: List[str] = field(default_factory=list)   # live engine: waiting for another robot or a plan


class Engine:
    def __init__(self, rows: int, cols: int, blocked: Set[Cell], robots: Dict[str, Cell], goals: Dict[str, Cell],
                 planner: Optional[Planner] = None, stability_gain: int = 3):
        self.rows, self.cols = rows, cols
        self.walls: Set[Cell] = set(blocked)                 # walls drawn or loaded
        self.dynamic: Set[Cell] = set()                      # cells taken by moving obstacles (a person)
        self.blocked: Set[Cell] = set(blocked)               # walls | dynamic: what robots must avoid
        self.pos: Dict[str, Cell] = dict(robots)
        self.goals: Dict[str, Cell] = dict(goals)          # the goals robots were given
        self.temp_goals: Dict[str, Cell] = {}               # stand-ins while a goal is cut off
        self._temp_map_version: Dict[str, int] = {}          # map version each stand-in was chosen for
        self.planner = planner or default_planner()
        self.stability_gain = stability_gain
        self.paths: Optional[Dict[str, List[Cell]]] = None  # remaining path per robot, from its current cell
        self.plan_by = ""
        self.plan_version = 0
        self.map_version = 0
        self.tick_no = 0
        self.stall: Dict[str, int] = {}
        self._dirty = True
        self._try_improve = False
        self._lacam: Optional[LaCAM] = None
        self._lacam_key = None
        self.rejected_plans = 0
        self.history: List[StepReport] = []
        # recording: initial state, every event with its tick, and every planner result
        self.record = {"rows": rows, "cols": cols, "blocked": sorted(self.blocked), "robots": dict(self.pos),
                       "goals": dict(self.goals), "stability_gain": stability_gain, "events": [], "plans": []}
        self._check_bounds()

    # --- events ---------------------------------------------------------------------

    def add_walls(self, cells: Sequence[Cell]) -> List[Cell]:
        """Block cells. Cells under a robot, outside the grid or already walls are skipped."""
        added = list(dict.fromkeys(tuple(c) for c in cells if self._inside(c) and tuple(c) not in self.walls
                                   and tuple(c) not in self.pos.values()))
        if added:
            self.walls |= set(added)
            self._reblock()
            self._map_changed()
            self._event("add_walls", cells=[list(c) for c in added])
        return added

    def remove_walls(self, cells: Sequence[Cell]) -> List[Cell]:
        removed = list(dict.fromkeys(tuple(c) for c in cells if tuple(c) in self.walls))
        if removed:
            self.walls -= set(removed)
            self._reblock()
            self._map_changed()
            self._try_improve = True
            self._event("remove_walls", cells=[list(c) for c in removed])
        return removed

    def set_obstacles(self, cells: Sequence[Cell]) -> Set[Cell]:
        """Replace the moving-obstacle cells (for example where a person is). Cells under a robot are skipped.

        Unlike walls these come and go every few steps; robots treat them as blocked
        while they last.
        """
        new = {tuple(c) for c in cells if self._inside(c) and tuple(c) not in self.pos.values()}
        if self._set_dynamic(new):
            self._event("obstacles", cells=sorted([list(c) for c in new]))
        return new

    def _reblock(self) -> None:
        self.blocked = self.walls | self.dynamic

    def _set_dynamic(self, new: Set[Cell]) -> bool:
        if new == self.dynamic:
            return False
        freed = bool(self.dynamic - new)
        self.dynamic = new
        self._reblock()
        self._map_changed()
        if freed:
            self._try_improve = True
        return True

    def set_goal(self, robot: str, cell: Cell) -> bool:
        """Give a robot a new goal. Refused for a blocked cell or another robot's goal."""
        cell = tuple(cell)
        if robot not in self.pos or not self._inside(cell) or cell in self.blocked:
            return False
        if any(g == cell for r, g in self.goals.items() if r != robot):
            return False
        self.goals[robot] = cell
        self._dirty = True
        self._event("set_goal", robot=robot, cell=list(cell))
        return True

    def delay(self, robot: str, ticks: int = 1) -> None:
        """Simulate a stall: the robot doesn't move for the next `ticks` steps."""
        if robot in self.pos and ticks > 0:
            self.stall[robot] = self.stall.get(robot, 0) + ticks
            self._event("delay", robot=robot, ticks=ticks)

    # --- the step ---------------------------------------------------------------------

    def tick(self) -> StepReport:
        goals = self.effective_goals()
        replanned, status, message = False, "following", ""

        if self.paths is not None and self._dirty:
            problems = plan_problems(self.paths, self.pos, goals, self.rows, self.cols, self.blocked)
            if problems:
                self.paths = None                            # no longer valid: must replan
            else:
                status = "kept"
            self._dirty = False

        if self.paths is None or self._try_improve:
            improving = self.paths is not None
            remaining = self._remaining_cost() if improving else None
            if improving and remaining - self._lower_bound(goals) < self.stability_gain:
                self._try_improve = False                    # not worth replanning
            else:
                r = self._call_planner(goals)
                if r.status == "solved":
                    problems = plan_problems(r.paths, self.pos, goals, self.rows, self.cols, self.blocked)
                    if problems:
                        self.rejected_plans += 1
                        status, message = "rejected", problems[0]
                        if not improving:
                            self.paths = None
                    elif improving and self._cost(r.paths) > remaining - self.stability_gain:
                        status, message = "kept", "new plan not enough shorter"
                    else:
                        self.paths = {k: list(v) for k, v in r.paths.items()}
                        self.plan_by = r.planner
                        self.plan_version += 1
                        replanned, status = True, "replanned"
                    self._try_improve = False
                elif not improving:
                    status = "planning" if r.status == "timeout" else "no plan"
                    message = r.message or r.status
                else:
                    self._try_improve = r.status == "timeout"

        report = self._execute(replanned, status, message)
        self.history.append(report)
        self.tick_no += 1
        return report

    def run(self, ticks: int) -> List[StepReport]:
        return [self.tick() for _ in range(ticks)]

    @property
    def arrived(self) -> bool:
        return all(self.pos[r] == self.goals[r] for r in self.pos)

    # --- goals ---------------------------------------------------------------------

    def effective_goals(self) -> Dict[str, Cell]:
        """Each robot's goal, or its temporary goal while the real one can't be reached."""
        grid = Grid(self.rows, self.cols, self.blocked)
        area = self._areas()
        reachable = {}
        for r in self.pos:
            g = self.goals[r]
            reachable[r] = g not in self.blocked and area.get(g) is not None and area.get(g) == area.get(self.pos[r])
        taken = {self.goals[r] for r in self.pos if reachable[r]}
        for r in list(self.temp_goals):
            if reachable[r]:
                del self.temp_goals[r]
                self._temp_map_version.pop(r, None)
                self._dirty = True
        out = {}
        for r in sorted(self.pos):
            if reachable[r]:
                out[r] = self.goals[r]
                continue
            # Keep a stand-in while the map is unchanged (so robots don't wander); pick
            # again after any map change, so an old choice can't end up blocking others.
            keep = self.temp_goals.get(r)
            if keep is not None and keep not in taken and self._temp_map_version.get(r) == self.map_version:
                taken.add(keep)                              # same map: the stand-in is still reachable
                out[r] = keep
                continue
            ok_cells = distances_to(grid, self.pos[r])
            if (keep is None or keep not in ok_cells or keep in taken
                    or self._temp_map_version.get(r) != self.map_version):
                keep = self._temporary_goal(grid, r, ok_cells, taken)
                if self.temp_goals.get(r) != keep:
                    self._dirty = True
                self.temp_goals[r] = keep
                self._temp_map_version[r] = self.map_version
            taken.add(keep)
            out[r] = keep
        return out

    def _areas(self) -> Dict[Cell, int]:
        """Label each free cell with its connected area. Cached until the map changes."""
        if getattr(self, "_areas_version", None) != self.map_version:
            labels: Dict[Cell, int] = {}
            n = 0
            for y in range(self.rows):
                for x in range(self.cols):
                    if (x, y) in self.blocked or (x, y) in labels:
                        continue
                    labels[(x, y)] = n
                    q = deque([(x, y)])
                    while q:
                        cx, cy = q.popleft()
                        for c in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                            if 0 <= c[0] < self.cols and 0 <= c[1] < self.rows and c not in self.blocked \
                                    and c not in labels:
                                labels[c] = n
                                q.append(c)
                    n += 1
            self._area_labels, self._areas_version = labels, self.map_version
        return self._area_labels

    def _temporary_goal(self, grid: Grid, robot: str, reachable: Dict[Cell, int], taken: Set[Cell]) -> Cell:
        """Nearest reachable free cell that isn't taken and where a parked robot is out of the way.

        First choice: at least 3 open sides (not in a corridor or a dead end) and not a
        cell that cuts the map in two (an articulation point, such as the only way out
        of a dead end). Then any cell with 3 open sides, then any free cell. Ties go to
        the lowest (x, y).
        """
        def open_sides(c):
            x, y = c
            return sum(grid.is_free(n) for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))
        cuts = self._cut_cells()
        order = sorted(reachable, key=lambda c: (reachable[c], c))
        for c in order:
            if c not in taken and open_sides(c) >= 3 and c not in cuts:
                return c
        for c in order:
            if c not in taken and open_sides(c) >= 3:
                return c
        for c in order:
            if c not in taken:
                return c
        return self.pos[robot]

    def _cut_cells(self) -> Set[Cell]:
        """Articulation points of the free cells (Tarjan, iterative). Cached until the map changes."""
        if getattr(self, "_cuts_version", None) == self.map_version:
            return self._cuts
        free = lambda c: 0 <= c[0] < self.cols and 0 <= c[1] < self.rows and c not in self.blocked
        nbrs = lambda c: [n for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1))
                          if free(n)]
        disc: Dict[Cell, int] = {}
        low: Dict[Cell, int] = {}
        cuts: Set[Cell] = set()
        t = 0
        for y in range(self.rows):
            for x in range(self.cols):
                root = (x, y)
                if not free(root) or root in disc:
                    continue
                disc[root] = low[root] = t; t += 1
                children = 0
                stack = [(root, None, iter(nbrs(root)))]
                while stack:
                    c, parent, it = stack[-1]
                    n = next(it, None)
                    if n is None:
                        stack.pop()
                        if parent is not None:
                            low[parent] = min(low[parent], low[c])
                            if parent != root and low[c] >= disc[parent]:
                                cuts.add(parent)
                        continue
                    if n == parent:
                        continue
                    if n in disc:
                        low[c] = min(low[c], disc[n])
                    else:
                        disc[n] = low[n] = t; t += 1
                        if c == root:
                            children += 1
                        stack.append((n, c, iter(nbrs(n))))
                if children > 1:
                    cuts.add(root)
        self._cuts, self._cuts_version = cuts, self.map_version
        return cuts

    # --- internals ---------------------------------------------------------------------

    def _call_planner(self, goals: Dict[str, Cell]) -> PlanResult:
        grid = Grid(self.rows, self.cols, set(self.blocked))
        agents = [Agent(r, self.pos[r], goals[r]) for r in sorted(self.pos)]
        key = (self.map_version, tuple(sorted(goals.items())), tuple(sorted(self.pos.items())))
        lacam = self._lacam if self._lacam_key == key else None
        r, self._lacam = self.planner(grid, agents, lacam)
        self._lacam_key = key if self._lacam is not None else None
        self.record["plans"].append({"tick": self.tick_no, "status": r.status, "planner": r.planner,
                                     "paths": {k: [list(c) for c in v] for k, v in (r.paths or {}).items()},
                                     "message": r.message})
        return r

    def _execute(self, replanned: bool, status: str, message: str) -> StepReport:
        before = dict(self.pos)
        want = {r: (self.paths[r][1] if self.paths and len(self.paths[r]) > 1 else self.pos[r]) for r in self.pos}
        held = {r for r in self.pos if want[r] != self.pos[r] and (want[r] in self.blocked or self.stall.get(r, 0) > 0)}
        grew = True
        while grew:
            grew = False
            for r in self.pos:
                if r not in held and want[r] != self.pos[r] and any(self.pos[h] == want[r] for h in held):
                    held.add(r)
                    grew = True
        for r in list(self.stall):
            self.stall[r] -= 1
            if self.stall[r] <= 0:
                del self.stall[r]
        after = {r: (self.pos[r] if r in held else want[r]) for r in self.pos}
        problems = step_problems(before, after, self.rows, self.cols, self.blocked)
        if problems:                                         # should never happen: hold everyone
            after = dict(before)
            held = set(self.pos)
            status, message = "rejected", "unsafe step blocked: " + problems[0]
            self.paths = None
        moved = sorted(r for r in self.pos if after[r] != before[r])
        if self.paths:
            for r in self.pos:                                # planned waits are steps too
                if r not in held and len(self.paths[r]) > 1:
                    self.paths[r] = self.paths[r][1:]
        self.pos = after
        if held:
            self._dirty = True                               # timing changed: re-check the plan
        if self.arrived and status in ("following", "kept"):
            status = "arrived"
        return StepReport(self.tick_no, moved, sorted(held), replanned, self.plan_by if self.paths else "",
                          status, message, self.plan_version)

    def _remaining_cost(self) -> int:
        total = 0
        for p in self.paths.values():
            last = len(p) - 1
            while last > 0 and p[last] == p[last - 1]:
                last -= 1
            total += last
        return total

    @staticmethod
    def _cost(paths) -> int:
        total = 0
        for p in paths.values():
            last = len(p) - 1
            while last > 0 and p[last] == p[last - 1]:
                last -= 1
            total += last
        return total

    def _lower_bound(self, goals) -> int:
        grid = Grid(self.rows, self.cols, self.blocked)
        return sum(distances_to(grid, goals[r]).get(self.pos[r], 0) for r in self.pos)

    def _map_changed(self) -> None:
        self.map_version += 1
        self._dirty = True

    def _inside(self, c) -> bool:
        return 0 <= c[0] < self.cols and 0 <= c[1] < self.rows

    def _check_bounds(self) -> None:
        for r, c in self.pos.items():
            if not self._inside(c) or c in self.blocked:
                raise ValueError(f"{r} starts on {c}, which is outside the grid or blocked")
        if len(set(self.pos.values())) != len(self.pos):
            raise ValueError("two robots start in the same cell")

    def _event(self, kind: str, **args) -> None:
        self.record["events"].append({"tick": self.tick_no, "kind": kind, **args})

    # --- record and replay ---------------------------------------------------------------

    def to_json(self) -> str:
        return json.dumps(self.record, sort_keys=True)

    @classmethod
    def replay(cls, record_json: str, planner: Optional[Planner] = None, ticks: Optional[int] = None,
               use_recorded_plans: bool = False) -> "Engine":
        """Rebuild a run from its record: same start, same events at the same ticks.

        With `use_recorded_plans`, the planner is replaced by the recorded planner
        results, so even a run that used a wall-clock budget replays exactly.
        """
        rec = json.loads(record_json)
        tup = lambda c: tuple(c)
        if use_recorded_plans:
            planner = cls._recorded_planner(rec)
        eng = cls._from_record(rec, planner)
        events = deque(rec["events"])
        last = max([e["tick"] for e in rec["events"]], default=0)
        n = ticks if ticks is not None else last + 1
        for _ in range(n):
            while events and events[0]["tick"] == eng.tick_no:
                e = events.popleft()
                if e["kind"] == "add_walls":
                    eng.add_walls([tup(c) for c in e["cells"]])
                elif e["kind"] == "remove_walls":
                    eng.remove_walls([tup(c) for c in e["cells"]])
                elif e["kind"] == "set_goal":
                    eng.set_goal(e["robot"], tup(e["cell"]))
                elif e["kind"] == "delay":
                    eng.delay(e["robot"], e["ticks"])
                elif e["kind"] == "obstacles":
                    eng.set_obstacles([tup(c) for c in e["cells"]])
                elif e["kind"] == "forecast":
                    eng.set_obstacles([tup(c) for c in e["cells"]], [tup(c) for c in e["moving"]],
                                      [(tup(c), a, b) for c, a, b in e["forecast"]])
                elif e["kind"] == "move_robot":
                    eng.move_robot(e["robot"], tup(e["cell"]))
                elif e["kind"] == "external":
                    eng.external = set(e["robots"])
                elif e["kind"] == "finish_move":
                    eng.finish_move(e["robot"])
                elif e["kind"] == "leave":
                    eng.leave(e["robot"], [tup(c) for c in e["cells"]])
                elif e["kind"] == "join":
                    eng.join(e["robot"], tup(e["cell"]))
                elif e["kind"] == "absent":
                    eng.add_absent(e["robot"], tup(e["goal"]), e["speed"])
                elif e["kind"] == "keep_out":
                    eng.keep_out([tup(c) for c in e["cells"]])
                elif e["kind"] == "halt":
                    eng.halt(e["robots"])
                elif e["kind"] == "service":
                    eng.service()
                elif e["kind"] == "cut_mode":
                    eng.cut_mode = e["mode"]
            eng.tick()
        return eng


    @classmethod
    def _from_record(cls, rec, planner) -> "Engine":
        tup = lambda c: tuple(c)
        return cls(rec["rows"], rec["cols"], {tup(c) for c in rec["blocked"]},
                   {k: tup(v) for k, v in rec["robots"].items()}, {k: tup(v) for k, v in rec["goals"].items()},
                   planner=planner, stability_gain=rec["stability_gain"])

    @classmethod
    def _recorded_planner(cls, rec):
        return _RecordedPlanner(rec["plans"])


class _RecordedPlanner:
    """Plays back recorded planner results in order."""

    def __init__(self, plans):
        self.plans = deque(plans)

    def __call__(self, grid, agents, lacam):
        if not self.plans:                   # past the end of the recording
            return PlanResult(status="timeout", message="no more recorded plans", planner=""), None
        p = self.plans.popleft()
        paths = {k: [tuple(c) for c in v] for k, v in p["paths"].items()} or None
        return PlanResult(status=p["status"], paths=paths, planner=p["planner"], message=p["message"]), None
