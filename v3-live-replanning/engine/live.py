"""The live engine (M2b): robots run at their own speeds, the plan's order is kept.

Differences from the synchronous `Engine` (M2a):
- Each robot needs `speeds[robot]` ticks per move, and `delay()` stalls a robot
  before its next move. A moving robot occupies both cells until it arrives.
- Execution follows the Action Dependency Graph (engine/executor.py): a robot
  starts a move only when the moves that must come first have finished, and a
  per-move shield checks the target cell against the latest map and the other
  robots. Running early or late never needs a replan.
- Replans start at a **commit cut** (Hönig et al. 2019, Algorithm 2, simplified
  to one cut step K for all robots): every move up to step K of the current plan
  is committed, robots keep executing up to K while the planner works, and the
  new plan starts from where the current plan has the robots at K. Old and new
  plan join into one plan, so no robot jumps or reverses mid-move. K is the first
  step no robot has started yet, plus `horizon` steps for planning time. If a
  committed move would enter a newly blocked cell, robots instead finish their
  current moves, stop, and the new plan starts from where they are.
- The planner is either a function (synchronous, as in M2a) or an object with
  `submit()` and `poll()`, such as `PlannerWorker` (a separate process). Only one
  job runs at a time; changes that arrive meanwhile are checked when its result
  comes back, and the result is used only if it is still valid.
- A watchdog replans if no robot can move for `watchdog_ticks` ticks while a plan
  is in force. Tests require that it never trips.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from planner import Agent, Grid, PlanResult

from .engine import Cell, Engine, StepReport
from .executor import at, build_dependencies, next_move
from .validate import plan_problems


@dataclass
class _Cut:
    k: Optional[int]                      # cut step in the current plan, or None: plan from where robots are
    config: Dict[str, Cell]               # where robots will be at the cut
    goals: Dict[str, Cell]
    map_version: int
    blocked: frozenset
    improving: bool = False
    old_cost: int = 0


def _is_async(planner) -> bool:
    return hasattr(planner, "submit") and hasattr(planner, "poll")


class LiveEngine(Engine):
    def __init__(self, rows: int, cols: int, blocked: Set[Cell], robots: Dict[str, Cell], goals: Dict[str, Cell],
                 planner=None, stability_gain: int = 3, speeds: Optional[Dict[str, int]] = None,
                 horizon: int = 0, watchdog_ticks: int = 60):
        super().__init__(rows, cols, blocked, robots, goals, planner=planner, stability_gain=stability_gain)
        self.speeds = {r: max(1, int((speeds or {}).get(r, 1))) for r in self.pos}
        self.horizon = horizon
        self.plan_paths: Optional[Dict[str, List[Cell]]] = None    # the plan, synchronous, from its origin
        self.progress: Dict[str, int] = {r: 0 for r in self.pos}   # steps of the plan each robot has done
        self.moving: Dict[str, Tuple[int, int, Cell]] = {}          # robot -> (step, ticks left, target)
        self.limit: Optional[Dict[str, int]] = None                 # no move may start at or after this step
        self.deps = {}
        self.watchdog_ticks = watchdog_ticks
        self.watchdog_trips = 0
        self.worker_restarts = 0
        self.stale_results = 0
        self._cut: Optional[_Cut] = None
        self._drain = False
        self._pending = None                                         # (job id, cut) while the worker plans
        self._job_id = 0
        self._still = 0
        self._failed_key = None
        self._replan = False                                         # the current plan can't be finished
        self.last_result: Optional[PlanResult] = None                # the plan robots are following
        self._deferred: Dict[str, Cell] = {}                         # robot moves waiting for a step to finish
        self.moved_robots: List[Tuple[int, str, Cell]] = []          # (tick, robot, cell) of moves done
        self.record.update({"engine": "live", "speeds": dict(self.speeds), "horizon": horizon,
                            "mode": "async" if _is_async(self.planner) else "sync"})

    # --- events ---------------------------------------------------------------------

    def add_walls(self, cells: Sequence[Cell]) -> List[Cell]:
        """As in M2a, but a cell a robot is moving into is never blocked either."""
        busy = set(self.pos.values()) | {m[2] for m in self.moving.values()}
        return super().add_walls([c for c in cells if tuple(c) not in busy])

    def set_obstacles(self, cells: Sequence[Cell]) -> Set[Cell]:
        """As in M2a, but a cell a robot is moving into is never blocked either."""
        busy = set(self.pos.values()) | {m[2] for m in self.moving.values()}
        return super().set_obstacles([c for c in cells if tuple(c) not in busy])

    def move_robot(self, robot: str, cell: Cell) -> bool:
        """Pick a robot up and put it down somewhere else (in the simulator, by dragging it).

        Refused while it is moving, or onto a wall or another robot. The current plan
        can't continue after a jump, so robots finish their current moves and plan
        again from where they are.
        """
        cell = tuple(cell)
        if robot not in self.pos or not self._inside(cell) or cell in self.walls:
            return False
        self._event("move_robot", robot=robot, cell=list(cell))
        if robot in self.moving:                                    # do it when the current step is done
            self._deferred[robot] = cell
            return True
        return self._move_now(robot, cell)

    def _move_now(self, robot: str, cell: Cell) -> bool:
        busy = set(self.pos.values()) | {m[2] for m in self.moving.values()}
        if cell in self.blocked or cell in busy:
            return False
        self.pos[robot] = cell
        self.plan_paths = None
        self.deps = {}
        self.limit = None
        self._cut = None
        self._replan = False
        self._try_improve = False
        self._failed_key = None
        self._drain = bool(self.moving)
        self._dirty = True
        self.moved_robots.append((self.tick_no, robot, cell))
        return True

    @property
    def arrived(self) -> bool:
        return not self.moving and all(self.pos[r] == self.goals[r] for r in self.pos)

    def occupied(self) -> Dict[str, Set[Cell]]:
        """The cells each robot occupies: its cell, plus its target while moving."""
        return {r: {self.pos[r]} | ({self.moving[r][2]} if r in self.moving else set()) for r in self.pos}

    # --- the step ---------------------------------------------------------------------

    def tick(self) -> StepReport:
        goals = self.effective_goals()
        status, message, replanned = "following", "", False

        if self._dirty:
            self._dirty = False
            if self.plan_paths is not None and not self._plan_still_valid(goals):
                self._invalidate()
            elif self.plan_paths is not None and self._cut is None:
                status = "kept"

        need = self.plan_paths is None or self._replan or self._cut is not None or self._try_improve
        if self._pending is not None:
            got = self._poll()
            if got is not None:
                replanned, status, message = self._apply(*got, goals)
            elif self.planner_overrun():
                self.planner.restart()
                self.worker_restarts += 1
                self._pending = None
                status, message = "planning", "planner restarted after overrunning"
            else:
                status = "planning"
        elif need:
            cut = self._cut or self._make_cut(goals)
            if cut is None:
                status = "planning"                                   # draining: wait for moves to finish
            else:
                self._cut = cut
                key = (cut.k, tuple(sorted(cut.config.items())), tuple(sorted(cut.goals.items())), cut.blocked)
                if key == self._failed_key:
                    status, message = "no plan", "no solution from here"
                else:
                    r = self._submit(cut)
                    if r is not None:
                        replanned, status, message = self._apply(self._job_id, r, goals)
                        if status == "no plan":
                            self._failed_key = key
                    else:
                        status = "planning"

        report = self._step(replanned, status, message)
        self.history.append(report)
        self.tick_no += 1
        return report

    # --- planning ---------------------------------------------------------------------

    def _plan_still_valid(self, goals) -> bool:
        for r, p in self.plan_paths.items():
            start = self.progress[r] + (1 if r in self.moving else 0)
            if p[-1] != goals[r]:
                return False
            if any(c in self.blocked for c in p[start + 1:]):
                return False
        return True

    def _invalidate(self) -> None:
        """The current plan can't be finished: a cut must be made (or redone)."""
        self._try_improve = False
        self._cut = None
        self._failed_key = None
        self._replan = True
        if self.plan_paths is not None:
            self.limit = {r: self.progress[r] + (1 if r in self.moving else 0) for r in self.pos}

    def _make_cut(self, goals) -> Optional[_Cut]:
        improving = self.plan_paths is not None and self._try_improve and self.limit is None
        snapshot = dict(goals=dict(goals), map_version=self.map_version, blocked=frozenset(self.blocked))
        if self.plan_paths is None or self._drain:
            if self.moving:                                        # finish current moves first
                self._drain = True
                self.limit = {r: self.progress[r] for r in self.pos}
                return None
            self._drain = False
            return _Cut(None, dict(self.pos), **snapshot)
        k_min = max(self.progress[r] + (1 if r in self.moving else 0) for r in self.pos)
        for k in sorted({k_min + self.horizon, k_min}, reverse=True):
            if self._prefix_free(k):
                config = {r: at(p, k) for r, p in self.plan_paths.items()}
                old = self._cost_from(k) if improving else 0
                if improving and old - self._lower_bound_from(config, goals) < self.stability_gain:
                    self._try_improve = False
                    return None
                self.limit = {r: k for r in self.pos}
                return _Cut(k, config, improving=improving, old_cost=old, **snapshot)
        self._drain = True                                         # a committed move would hit a wall
        self.limit = {r: self.progress[r] for r in self.pos}
        return None if self.moving else self._make_cut(goals)

    def _prefix_free(self, k: int) -> bool:
        for r, p in self.plan_paths.items():
            start = self.progress[r] + (1 if r in self.moving else 0)
            if any(at(p, t) in self.blocked for t in range(start + 1, k + 1)):
                return False
        return True

    def _cost_from(self, k: int) -> int:
        total = 0
        for p in self.plan_paths.values():
            last = len(p) - 1
            while last > 0 and p[last] == p[last - 1]:
                last -= 1
            total += max(0, last - k)
        return total

    def _lower_bound_from(self, config, goals) -> int:
        from planner import distances_to
        grid = Grid(self.rows, self.cols, self.blocked)
        return sum(distances_to(grid, goals[r]).get(config[r], 0) for r in config)

    def _submit(self, cut: _Cut) -> Optional[PlanResult]:
        grid = Grid(self.rows, self.cols, set(cut.blocked))
        agents = [Agent(r, cut.config[r], cut.goals[r]) for r in sorted(cut.config)]
        self._job_id += 1
        if _is_async(self.planner):
            self.planner.submit(self._job_id, grid, agents)
            self._pending = (self._job_id, cut)
            return None
        key = (cut.map_version, tuple(sorted(cut.goals.items())), tuple(sorted(cut.config.items())))
        lacam = self._lacam if self._lacam_key == key else None
        r, self._lacam = self.planner(grid, agents, lacam)
        self._lacam_key = key if self._lacam is not None else None
        self._record_plan(r)
        return r

    def _poll(self):
        got = self.planner.poll(self.tick_no)
        if got is None:
            return None
        job_id, r = got
        if job_id != self._pending[0]:
            return None
        self._pending = None
        self._record_plan(r)
        return job_id, r

    def planner_overrun(self) -> bool:
        check = getattr(self.planner, "overrun", None)
        return bool(check and check())

    def _record_plan(self, r: PlanResult) -> None:
        self.record["plans"].append({"tick": self.tick_no, "status": r.status, "planner": r.planner,
                                     "paths": {k: [list(c) for c in v] for k, v in (r.paths or {}).items()},
                                     "message": r.message})

    def _apply(self, job_id, r: PlanResult, goals) -> Tuple[bool, str, str]:
        """Use, keep or drop a planner result. Returns (replanned, status, message)."""
        cut = self._cut
        if cut is None:                                            # superseded while planning
            return False, "planning", ""
        if r.status != "solved":
            if cut.improving:
                self._cut, self.limit, self._try_improve = None, None, r.status == "timeout"
                return False, "kept", ""
            return False, ("planning" if r.status == "timeout" else "no plan"), r.message or r.status
        own = plan_problems(r.paths, cut.config, cut.goals, self.rows, self.cols, set(cut.blocked))
        if own:
            self.rejected_plans += 1
            if cut.improving:
                self._cut, self.limit, self._try_improve = None, None, False
                return False, "rejected", own[0]
            return False, "rejected", own[0]
        now = plan_problems(r.paths, cut.config, goals, self.rows, self.cols, self.blocked)
        if now or (cut.k is not None and not self._prefix_free(cut.k)):
            self.stale_results += 1                               # the map or goals changed meanwhile
            self._cut = None
            if self.plan_paths is not None and not self._plan_still_valid(goals):
                self._invalidate()
            return False, "planning", "result out of date: " + (now[0] if now else "committed moves now blocked")
        if cut.improving and self._cost(r.paths) > cut.old_cost - self.stability_gain:
            self._cut, self.limit, self._try_improve = None, None, False
            return False, "kept", "new plan not enough shorter"
        self._splice(cut, r)
        return True, "replanned", ""

    def _splice(self, cut: _Cut, r: PlanResult) -> None:
        if cut.k is None:
            self.plan_paths = {k: list(v) for k, v in r.paths.items()}
            self.progress = {k: 0 for k in self.pos}
        else:
            joined = {}
            for rid, new in r.paths.items():
                old = self.plan_paths[rid]
                joined[rid] = [at(old, t) for t in range(cut.k + 1)] + list(new[1:])
            low = min(self.progress.values())                       # drop steps every robot has done
            self.plan_paths = {rid: p[low:] for rid, p in joined.items()}
            self.progress = {rid: n - low for rid, n in self.progress.items()}
            self.moving = {rid: (k - low, left, to) for rid, (k, left, to) in self.moving.items()}
        self.deps = build_dependencies(self.plan_paths)
        self.last_result = r
        self.plan_by = r.planner
        self.plan_version += 1
        self.limit = None
        self._cut = None
        self._try_improve = False
        self._failed_key = None
        self._replan = False

    # --- execution ---------------------------------------------------------------------

    def _step(self, replanned: bool, status: str, message: str) -> StepReport:
        arrived_now = []
        for r in sorted(self.moving):
            k, left, to = self.moving[r]
            if left <= 1:
                del self.moving[r]
                self.pos[r] = to
                self.progress[r] = k + 1
                arrived_now.append(r)
            else:
                self.moving[r] = (k, left - 1, to)
        for r in sorted(self._deferred):
            if r not in self.moving:
                self._move_now(r, self._deferred.pop(r))            # refused if the cell was taken meanwhile
        cells = {c: r for r, occ in self.occupied().items() for c in occ}
        started, held, waiting = [], [], []
        for r in sorted(self.pos):
            stalled = self.stall.get(r, 0) > 0
            if stalled:
                self.stall[r] -= 1
                if self.stall[r] <= 0:
                    del self.stall[r]
            if r in self.moving or self.plan_paths is None:
                continue
            p = self.plan_paths[r]
            k = next_move(p, self.progress[r])
            if k is None:
                continue
            if self.limit is not None and k >= self.limit[r]:
                waiting.append(r)
                continue
            if stalled:
                held.append(r)
                continue
            if any(self.progress[j] < n for j, n in self.deps.get((r, k), {}).items()):
                waiting.append(r)
                continue
            to = p[k + 1]
            # Per-move shield, independent of the plan: next cell adjacent, free, unoccupied.
            if (abs(to[0] - self.pos[r][0]) + abs(to[1] - self.pos[r][1]) != 1 or to in self.blocked
                    or not self._inside(to) or cells.get(to, r) != r):
                held.append(r)
                continue
            self.moving[r] = (k, self.speeds[r], to)
            cells[to] = r
            started.append(r)

        if started or arrived_now or self.moving or self.limit is not None or self._pending or self.stall \
                or self.plan_paths is None or self.arrived:
            self._still = 0
        else:
            self._still += 1
            if self._still >= self.watchdog_ticks and not all(
                    self.pos[r] == self.plan_paths[r][-1] for r in self.pos):
                self.watchdog_trips += 1                             # should never happen: replan from here
                self._still = 0
                self._drain = True
                self._invalidate()
                status, message = "rejected", "watchdog: no robot could move"
        if self.arrived and status in ("following", "kept"):
            status = "arrived"
        return StepReport(self.tick_no, started, held, replanned, self.plan_by if self.plan_paths else "",
                          status, message, self.plan_version, waiting)

    # --- record and replay ---------------------------------------------------------------

    @classmethod
    def _from_record(cls, rec, planner) -> "LiveEngine":
        tup = lambda c: tuple(c)
        return cls(rec["rows"], rec["cols"], {tup(c) for c in rec["blocked"]},
                   {k: tup(v) for k, v in rec["robots"].items()}, {k: tup(v) for k, v in rec["goals"].items()},
                   planner=planner, stability_gain=rec["stability_gain"], speeds=rec["speeds"],
                   horizon=rec["horizon"])

    @classmethod
    def _recorded_planner(cls, rec):
        return _RecordedAsync(rec["plans"]) if rec.get("mode") == "async" else super()._recorded_planner(rec)


class _RecordedAsync:
    """Plays back a worker's recorded results at the ticks they arrived."""

    def __init__(self, plans):
        self.plans = list(plans)
        self.job = None

    def submit(self, job_id, grid, agents):
        self.job = job_id

    def poll(self, tick):
        if self.job is None or not self.plans or self.plans[0]["tick"] > tick:
            return None
        p = self.plans.pop(0)
        paths = {k: [tuple(c) for c in v] for k, v in p["paths"].items()} or None
        job, self.job = self.job, None
        return job, PlanResult(status=p["status"], paths=paths, planner=p["planner"], message=p["message"])
