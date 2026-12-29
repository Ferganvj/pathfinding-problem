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
- Two switchable features make reroutes faster; both default off, so the
  behaviour above is the reference:
  - `cut="per-robot"`: each robot gets its own cut step (closer to Hönig et al.'s
    Algorithm 2). A robot commits up to `horizon` steps of its own route, stopping
    short of any newly blocked cell, and the commits are cut back until no
    committed move waits on one that isn't. Robots the change doesn't touch keep
    moving while the planner works, and nobody has to wait for a slow robot to
    catch up to a shared step first.
  - `service()`: call it between ticks to process map changes, submit planner
    jobs and use their results straight away instead of on the next tick. Calls
    that change anything are recorded, so replays stay exact.
- Moving obstacles with a forecast (M5b, optional: `set_obstacles(cells, moving, forecast)`).
  Without a forecast, a moving obstacle's cells are blocked for as long as it is in
  them, and the plan changes as it walks. With one, its cells are only taken for a
  while: the planner gets (cell, step) pairs each robot must stay out of, worked out
  from that robot's own speed, and the plan stays valid while the obstacle moves as
  expected. Three rules make this work without a shared clock:
  - Planned waits are normally dropped (only order matters). A robot keeps one only
    if running on now would meet the forecast.
  - Right of way: a robot doesn't start a move into a cell the obstacle is expected
    to take before the move would be over.
  - The shield doesn't use the forecast: no move starts into a cell the obstacle is
    seen in now, whatever was predicted.
  If no plan fits the forecast, the obstacle's cells count as blocked for
  `REACTIVE_TICKS` ticks, which is the behaviour without a forecast.
- Real robots (M6): moves of robots in `external` don't end by the clock but when
  `finish_move()` says so. Until then the robot keeps both cells. A robot that can't be
  counted on (silent, stuck, off its place) is taken out of the plan with `leave()`, its
  cells blocked for the others, and comes back with `join()`.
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


REACTIVE_TICKS = 10                       # how long to ignore forecasts after no plan fitted one
PATIENCE_TICKS = 20                       # a plan stands if giving way for this long in all is enough
RIGHT_OF_WAY_MOVES = 1                    # a cell must stay free for this many of the robot's moves


@dataclass
class _Cut:
    k: Optional[int]                      # cut step in the current plan, or None: plan from where robots are
    config: Dict[str, Cell]               # where robots will be at the cut
    goals: Dict[str, Cell]
    map_version: int
    blocked: frozenset
    improving: bool = False
    old_cost: int = 0
    ks: Optional[Dict[str, int]] = None   # per-robot cut steps (cut="per-robot"); k is then their maximum
    avoid: Optional[Dict[str, frozenset]] = None   # (cell, plan step) pairs from the forecast, per robot


def _is_async(planner) -> bool:
    return hasattr(planner, "submit") and hasattr(planner, "poll")


class LiveEngine(Engine):
    def __init__(self, rows: int, cols: int, blocked: Set[Cell], robots: Dict[str, Cell], goals: Dict[str, Cell],
                 planner=None, stability_gain: int = 3, speeds: Optional[Dict[str, int]] = None,
                 horizon: int = 0, watchdog_ticks: int = 60, cut: str = "shared"):
        self.out: Dict[str, Dict] = {}                               # robots not in the plan: goal, speed, cells
        super().__init__(rows, cols, blocked, robots, goals, planner=planner, stability_gain=stability_gain)
        self.speeds = {r: max(1, int((speeds or {}).get(r, 1))) for r in self.pos}
        self.horizon = horizon
        self.cut_mode = cut                                          # "shared" or "per-robot"; may change any time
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
        self._between: Optional[Tuple[bool, str, str]] = None        # what service() did since the last tick
        self.external: Set[str] = set()                              # robots whose moves end by finish_move()
        self._landed: Set[str] = set()
        self.halted: Set[str] = set()                                # robots that may not start a move, see halt()
        self.no_entry: Set[Cell] = set()                             # cells no robot may move into, see keep_out()
        self.waiting_ticks = 0                                       # robot-ticks spent waiting at a cut
        self.passing: Set[Cell] = set()                              # cells moving obstacles with a forecast are in
        self.forecast: Dict[Cell, List[Tuple[int, int]]] = {}       # cell -> [(from tick, until tick)]
        self._obstacles = (set(), set(), {})                         # what set_obstacles was last given
        self._forecasts_used = False
        self._reactive_until = -1
        self._waited: Dict[str, int] = {}                            # ticks of the current planned wait already done
        self.yields = 0                                              # robot-ticks spent giving a forecast obstacle way
        self.record.update({"engine": "live", "speeds": dict(self.speeds), "horizon": horizon, "cut": cut,
                            "mode": "async" if _is_async(self.planner) else "sync"})

    # --- events ---------------------------------------------------------------------

    def add_walls(self, cells: Sequence[Cell]) -> List[Cell]:
        """As in M2a, but a cell a robot is moving into is never blocked either."""
        busy = set(self.pos.values()) | {m[2] for m in self.moving.values()}
        return super().add_walls([c for c in cells if tuple(c) not in busy])

    def set_obstacles(self, cells: Sequence[Cell], moving: Sequence[Cell] = (),
                      forecast: Sequence[Tuple[Cell, int, int]] = ()) -> Set[Cell]:
        """As in M2a, but a cell a robot is moving into is never blocked either.

        `moving` are cells taken right now by obstacles that have a forecast, and
        `forecast` lists (cell, from, until) in ticks from now. Those cells aren't
        blocked for good; plans avoid them for that time only.
        """
        moving = {tuple(c) for c in moving if self._inside(c)}
        windows: Dict[Cell, List[Tuple[int, int]]] = {}
        for c, a, b in forecast:
            if self._inside(c) and b > a:
                windows.setdefault(tuple(c), []).append((self.tick_no + int(a), self.tick_no + int(b)))
        self._forecasts_used = self._forecasts_used or bool(moving or windows)
        if not self._forecasts_used:                                 # as in M2b, recorded only when it changes
            busy = set(self.pos.values()) | {m[2] for m in self.moving.values()}
            return super().set_obstacles([c for c in cells if tuple(c) not in busy])
        new = ({tuple(c) for c in cells if self._inside(c)}, moving, windows)
        if any(new) or any(self._obstacles):
            self._event("forecast", cells=sorted(list(c) for c in cells), moving=sorted(list(c) for c in moving),
                        forecast=sorted([list(c), int(a), int(b)] for c, a, b in forecast))
        self._obstacles = new
        self._use_obstacles()
        return set(self.dynamic)

    @property
    def reactive(self) -> bool:
        """True while forecasts are ignored because no plan fitted one."""
        return self.tick_no < self._reactive_until

    def _use_obstacles(self) -> None:
        """Split the obstacles last given into blocked cells and forecast ones."""
        cells, moving, windows = self._obstacles
        if self.reactive:
            cells, moving, windows = cells | moving, set(), {}
        if windows or self.forecast:
            self._dirty = True                                       # the plan's timing must be checked again
        self.passing, self.forecast = set(moving), windows
        busy = set(self.pos.values()) | {m[2] for m in self.moving.values()}
        self._set_dynamic({c for c in cells if c not in busy})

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
        if cell in self.blocked or cell in self.passing or cell in busy:
            return False
        self.pos[robot] = cell
        self._waited.pop(robot, None)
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

    def finish_move(self, robot: str) -> bool:
        """A real robot has reached the cell it was moving into. Takes effect on the next tick."""
        if robot not in self.moving:
            return False
        self._event("finish_move", robot=robot)
        self._landed.add(robot)
        return True

    # --- robots the plan can't count on ----------------------------------------------------

    def leave(self, robot: str, cells: Sequence[Cell]) -> bool:
        """Take a robot out of the plan, for example because it doesn't answer, or isn't where
        it should be. `cells` is where it is or may still get to: blocked for the others until
        it is back. Call it again to update the cells of a robot that is out.

        Safe at any time, also in the middle of its move. The others' plan stays in force
        where it avoids those cells: whatever else the robot was going to pass, it won't.
        """
        cells = {tuple(c) for c in cells if self._inside(c)}
        if robot in self.out:
            if self.out[robot]["cells"] == cells:
                return True
            self._event("leave", robot=robot, cells=sorted(list(c) for c in cells))
            self.out[robot]["cells"] = cells
        elif robot in self.pos:
            self._event("leave", robot=robot, cells=sorted(list(c) for c in cells))
            self.out[robot] = {"goal": self.goals.pop(robot), "speed": self.speeds.pop(robot), "cells": cells}
            for d in (self.pos, self.progress, self.moving, self.stall, self.temp_goals, self._temp_map_version,
                      self._waited, self._deferred):
                d.pop(robot, None)
            self._landed.discard(robot)
            if self.plan_paths is not None:
                del self.plan_paths[robot]
                self.deps = {(r, k): {j: n for j, n in need.items() if j != robot}
                             for (r, k), need in self.deps.items() if r != robot}
            self._robots_changed()
        else:
            return False
        self._reserve()
        return True

    def join(self, robot: str, cell: Cell) -> bool:
        """Put a robot that is out back into the plan, standing in `cell`."""
        cell = tuple(cell)
        others = set().union(*(o["cells"] for r, o in self.out.items() if r != robot))
        if robot not in self.out or not self._inside(cell) or cell in (self.walls | self.dynamic | self.passing | others) \
                or any(cell in c for c in self._cells_in_use().values()):
            return False
        self._event("join", robot=robot, cell=list(cell))
        o = self.out.pop(robot)
        self.pos[robot], self.goals[robot], self.speeds[robot], self.progress[robot] = cell, o["goal"], o["speed"], 0
        self._robots_changed()
        if self.plan_paths is not None:
            if any(cell in p[self._committed(r):] for r, p in self.plan_paths.items()):
                self.plan_paths, self.deps = None, {}                # a plan from before it left leads through here:
                self._drain = bool(self.moving)                      # finish what is under way, then plan anew
            else:
                self.plan_paths[robot] = [cell]
        self._reserve()
        return True

    def add_absent(self, robot: str, goal: Cell, speed: int) -> None:
        """A robot that hasn't been seen yet. `join()` it once it has."""
        if robot in self.pos or robot in self.out:
            raise ValueError(f"{robot} is here already")
        self._event("absent", robot=robot, goal=list(goal), speed=speed)
        self.out[robot] = {"goal": tuple(goal), "speed": max(1, int(speed)), "cells": set()}

    def _robots_changed(self) -> None:
        """Whatever is being planned is for another set of robots."""
        self._cut = self._pending = self.limit = self._failed_key = None
        self._replan = self._try_improve = self._drain = False
        self._dirty = True

    def _reblock(self) -> None:
        super()._reblock()
        if self.out:
            here = {c for cells in self._cells_in_use().values() for c in cells}
            self.blocked |= set().union(*(o["cells"] for o in self.out.values())) - here

    def _reserve(self) -> None:
        """Bring the blocked cells up to date with the robots that are out."""
        before = self.blocked
        self._reblock()
        if self.blocked != before:
            self._map_changed()
            self._try_improve = self._try_improve or bool(before - self.blocked)

    def halt(self, robots: Sequence[str]) -> None:
        """These robots start no move until told otherwise (each call replaces the last)."""
        new = set(robots)
        if new != self.halted:
            self.halted = new
            self._event("halt", robots=sorted(new))

    def keep_out(self, cells: Sequence[Cell]) -> None:
        """No robot starts a move into these cells until told otherwise (each call replaces the last).

        For cells that turned bad under a robot: they can't be blocked while it is there,
        but nobody may follow it in when it leaves.
        """
        new = {tuple(c) for c in cells if self._inside(c)}
        if new != self.no_entry:
            self.no_entry = new
            self._event("keep_out", cells=sorted(list(c) for c in new))

    @property
    def arrived(self) -> bool:
        return not self.moving and not self.out and all(self.pos[r] == self.goals[r] for r in self.pos)

    def occupied(self) -> Dict[str, Set[Cell]]:
        """The cells each robot occupies: its cell, plus its target while moving; for a robot
        that is out, the cells reserved for it."""
        return {**self._cells_in_use(), **{r: set(o["cells"]) for r, o in self.out.items()}}

    def _cells_in_use(self) -> Dict[str, Set[Cell]]:
        return {r: {self.pos[r]} | ({self.moving[r][2]} if r in self.moving else set()) for r in self.pos}

    # --- the step ---------------------------------------------------------------------

    @property
    def external(self) -> Set[str]:
        return self._external

    @external.setter
    def external(self, robots) -> None:
        self._external = set(robots)
        if self._external:
            self._event("external", robots=sorted(self._external))

    @property
    def cut_mode(self) -> str:
        return self._cut_mode

    @cut_mode.setter
    def cut_mode(self, mode: str) -> None:
        if mode not in ("shared", "per-robot"):
            raise ValueError(f"cut must be 'shared' or 'per-robot', not {mode!r}")
        if getattr(self, "_cut_mode", mode) != mode and hasattr(self, "record"):
            self._event("cut_mode", mode=mode)
        self._cut_mode = mode

    def tick(self) -> StepReport:
        if self.out:
            self._reserve()                                          # a cell may have come free under a reservation
        goals = self.effective_goals()
        status, message, replanned, _ = self._plan_phase(goals)
        if self._between is not None:                              # service() ran since the last tick
            b_replanned, b_status, b_message = self._between
            self._between = None
            if b_replanned or (b_status in ("no plan", "rejected") and status in ("following", "kept", "planning")):
                replanned = replanned or b_replanned
                if not replanned or status in ("following", "kept", "planning"):
                    status, message = b_status, b_message or message
        report = self._step(replanned, status, message)
        self.history.append(report)
        self.tick_no += 1
        return report

    def service(self) -> bool:
        """Between ticks: handle map changes, submit a planner job, use a finished result.

        Robots still only move on ticks; this only stops planning from waiting for
        one. Returns True if anything changed (such calls are recorded for replay).
        """
        goals = self.effective_goals()
        was = (self._pending, self._cut, self.plan_version, self._dirty, self.worker_restarts)
        status, message, replanned, acted = self._plan_phase(goals)
        if not acted and was == (self._pending, self._cut, self.plan_version, self._dirty, self.worker_restarts):
            return False
        self._event("service")
        if replanned or status in ("no plan", "rejected") or self._between is None:
            self._between = (replanned or bool(self._between and self._between[0]), status, message)
        return True

    def _plan_phase(self, goals) -> Tuple[str, str, bool, bool]:
        """Map changes, planner jobs and results. Returns (status, message, replanned, acted)."""
        status, message, replanned, acted = "following", "", False, False
        if not self.pos:
            return status, message, replanned, acted

        if self._cut is not None and self._pending is None and (self._cut.blocked != self.blocked or self._cut.goals != goals):
            # What we were trying to plan for is no longer true. Without this, robots that had no
            # solution would go on trying the old map after the obstacle has gone.
            self._cut = self.limit = self._failed_key = None
            self._replan, self._dirty = False, True
        if self._dirty:
            self._dirty = False
            acted = True
            if self.plan_paths is not None and not self._plan_still_valid(goals):
                if self._pending is not None and self._cut_still_usable(goals):
                    # Let the job finish; its plan is checked against the latest map when it
                    # arrives. Starting over on every change would mean that no plan ever
                    # lands while changes keep coming faster than the planner answers.
                    self._cut.improving = False
                    self._try_improve = False
                    self._replan = True
                else:
                    self._invalidate()
            elif self.plan_paths is not None and self._cut is None:
                status = "kept"

        need = self.plan_paths is None or self._replan or self._cut is not None or self._try_improve
        if self._pending is not None:
            got = self._poll()
            if got is not None:
                acted = True
                replanned, status, message = self._apply(*got, goals)
            elif self.planner_overrun():
                acted = True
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
        return status, message, replanned, acted

    # --- planning ---------------------------------------------------------------------

    def _committed(self, r: str) -> int:
        """The plan step a robot is at or committed to: the end of the move under way.

        Not progress + 1: progress only advances when a move ends, so a robot whose
        plan waits before its current move is further along than that."""
        return self.moving[r][0] + 1 if r in self.moving else self.progress[r]

    def _plan_still_valid(self, goals) -> bool:
        for r, p in self.plan_paths.items():
            start = self._committed(r)
            if p[-1] != goals[r]:
                return False
            if any(c in self.blocked for c in p[start + 1:]):
                return False
        return not any(self._meets(r, False, patience=PATIENCE_TICKS) and self._meets(r, True, patience=PATIENCE_TICKS)
                       for r in self.plan_paths)

    # --- timing against the forecast ------------------------------------------------------

    def _taken(self, cell: Cell, a: float, b: float) -> bool:
        """Is `cell` forecast to be taken at some time between ticks a and b?"""
        return any(a < until and since < b for since, until in self.forecast.get(cell, ()))

    def _way_clear(self, r: str, to: Cell, t: int) -> bool:
        """Right of way: may robot r start into `to` at tick t, by the forecast?
        It must be free until the robot could be out of it again."""
        return not self._taken(to, t, t + RIGHT_OF_WAY_MOVES * self.speeds[r])

    def _meets(self, r: str, waits: bool, upto: Optional[int] = None, patience: int = 0) -> bool:
        """Would robot r, carrying on from now, be in a cell while an obstacle is forecast there?

        `waits`: with the plan's waits, or without them (as the executor drops them).
        `upto`: only look at moves before this plan step. The cell the robot is in, and
        the one it is moving into, don't count: nothing can be done about those.
        `patience`: allow up to this many ticks in all of giving way before moves, as the
        executor does. A plan that needs only that is still a good plan.
        """
        if not self.forecast:
            return False
        end = max(until for w in self.forecast.values() for _, until in w)
        p, s = self.plan_paths[r], self.speeds[r]
        t, k = self.tick_no, self.progress[r]
        if r in self.moving:
            k, t = self.moving[r][0] + 1, t + self.moving[r][1]
        elif waits:
            t -= self._waited.get(r, 0)
        cell, since = None, t                                        # the first cell is exempt
        last = len(p) - 1 if upto is None else min(upto, len(p) - 1)
        for i in range(k, last):
            if p[i + 1] == p[i]:
                t += s if waits else 0
                continue
            t = max(t, self.tick_no)
            while patience > 0 and not self._way_clear(r, p[i + 1], t):
                t, patience = t + 1, patience - 1
            if cell is not None and self._taken(cell, since, t + s):
                return True
            if t > end:
                return False
            cell, since = p[i + 1], t
            t += s
        return cell is not None and self._taken(cell, since, float("inf") if upto is None else t)

    def _avoid(self, config: Dict[str, Cell], k_cut: Optional[int], steps: Optional[int] = None) -> Dict[str, frozenset]:
        """The forecast as (cell, step) pairs per robot, for a plan starting at the cut.

        Robot r is at the cut `offset` ticks from now and takes `speeds[r]` ticks per
        step. In step t's cell it stays from the start of the move in (step t-1) to the
        end of the move out (step t+1). Its own start cell is left out: a robot can't
        be told not to be where it is.

        The cut is at step `k_cut` of the current plan or, with per-robot cuts, `steps`
        steps from now; neither: it is here and now.
        """
        if not self.forecast:
            return {}
        out = {}
        for r, start in config.items():
            s, offset = self.speeds[r], 0
            if r in self.moving:
                offset = self.moving[r][1] - s                       # the move under way is step one
            if k_cut is not None:
                offset += (k_cut - self._committed(r) + (r in self.moving)) * s
            elif steps is not None:
                offset += steps * s
            t0 = self.tick_no + offset
            pairs = set()
            for cell, windows in self.forecast.items():
                if cell == start:
                    continue
                for since, until in windows:
                    lo = max(1, (since - t0) // s)                   # (t+1)·s > since-t0  and  (t-1)·s < until-t0
                    hi = -(-(until - t0) // s)
                    pairs.update((cell, t) for t in range(lo, hi + 1)
                                 if (t + 1) * s > since - t0 and (t - 1) * s < until - t0)
            if pairs:
                out[r] = frozenset(pairs)
        return out

    def _cut_still_usable(self, goals) -> bool:
        """Could a plan from the cut being planned still be joined on? (Its map may be out of date.)"""
        cut = self._cut
        return cut is not None and cut.goals == goals and (cut.k is None or self._cut_prefix_free(cut))

    def _invalidate(self) -> None:
        """The current plan can't be finished: a cut must be made (or redone)."""
        self._try_improve = False
        self._cut = None
        self._failed_key = None
        self._replan = True
        if self.plan_paths is not None:
            self.limit = {r: self._committed(r) for r in self.pos}

    def _make_cut(self, goals) -> Optional[_Cut]:
        improving = self.plan_paths is not None and self._try_improve and self.limit is None
        snapshot = dict(goals=dict(goals), map_version=self.map_version, blocked=frozenset(self.blocked))
        if self.plan_paths is None or self._drain:
            if self.moving:                                        # finish current moves first
                self._drain = True
                self.limit = {r: self.progress[r] for r in self.pos}
                return None
            self._drain = False
            return _Cut(None, dict(self.pos), avoid=self._avoid(self.pos, None), **snapshot)
        if self.cut_mode == "per-robot":
            return self._robot_cut(goals, improving, snapshot)
        k_min = max(self._committed(r) for r in self.pos)
        for k in sorted({k_min + self.horizon, k_min}, reverse=True):
            if self._prefix_free(k):
                if k > k_min and any(self._meets(r, True, k) for r in self.pos):
                    continue                                       # don't commit to walking into the obstacle's way
                config = {r: at(p, k) for r, p in self.plan_paths.items()}
                old = self._cost_from(k) if improving else 0
                if improving and old - self._lower_bound_from(config, goals) < self.stability_gain:
                    self._try_improve = False
                    return None
                self.limit = {r: k for r in self.pos}
                return _Cut(k, config, improving=improving, old_cost=old, avoid=self._avoid(config, k), **snapshot)
        self._drain = True                                         # a committed move would hit a wall
        self.limit = {r: self.progress[r] for r in self.pos}
        return None if self.moving else self._make_cut(goals)

    def _robot_cut(self, goals, improving, snapshot) -> Optional[_Cut]:
        """Each robot's own cut step: up to `horizon` steps ahead, short of blocked
        cells, then cut back until no committed move depends on an uncommitted one."""
        paths = self.plan_paths
        lo = {r: self._committed(r) for r in self.pos}
        if any(at(paths[r], lo[r]) in self.blocked for r in paths):
            self._drain = True                                     # a move under way ends in a blocked cell
            self.limit = {r: self.progress[r] for r in self.pos}
            return None if self.moving else self._make_cut(goals)
        ks = {}
        for r, p in paths.items():
            k, moves = lo[r], 0
            for t in range(lo[r] + 1, len(p)):                     # the horizon counts moves: waits take no
                if p[t] == p[t - 1]:                               # committing, and would use it up for nothing
                    continue
                if moves == self.horizon or p[t] in self.blocked or self._meets(r, True, t):
                    break
                k, moves = t, moves + 1
            ks[r] = k
        changed = True
        while changed:                                             # shrink only: ends at lo at worst
            changed = False
            for j in sorted(paths):
                for s in range(lo[j], ks[j]):
                    need = self.deps.get((j, s))
                    if need and any(n > ks[r] for r, n in need.items()):
                        ks[j] = s
                        changed = True
                        break
        config = {r: at(paths[r], ks[r]) for r in paths}
        if len(set(config.values())) < len(config):                # can't happen; drain rather than guess
            self._drain = True
            self.limit = {r: self.progress[r] for r in self.pos}
            return None if self.moving else self._make_cut(goals)
        old = self._cost_from_ks(ks) if improving else 0
        if improving and old - self._lower_bound_from(config, goals) < self.stability_gain:
            self._try_improve = False
            return None
        self.limit = dict(ks)
        return _Cut(max(ks.values()), config, improving=improving, old_cost=old, ks=ks,
                    avoid=self._avoid(config, None, self._retimed(ks)[1]), **snapshot)

    def _retimed(self, ks: Dict[str, int]) -> Tuple[Dict[str, List[Cell]], int]:
        """The moves still to do before each robot's own cut, packed into as few steps as
        their order allows. Returns (path per robot from where it is, number of steps).

        Robots can be at very different steps of the plan. Joining the new plan on at
        the largest of them would give the others long waits, and more with every replan.
        """
        paths = self.plan_paths
        left = {r: [s for s in range(self.progress[r], ks[r]) if at(paths[r], s + 1) != at(paths[r], s)] for r in paths}
        when: Dict[Tuple[str, int], int] = {}
        todo = sorted((s, r) for r, steps in left.items() for s in steps)
        while todo:
            later = []
            for s, r in todo:
                before = [(r, q) for q in left[r] if q < s][-1:]
                need = [(j, q) for j, n in self.deps.get((r, s), {}).items() for q in left[j] if q < n]
                if any(m not in when for m in before + need):
                    later.append((s, r))
                    continue
                # after its own previous move, and no earlier than the robots that must leave first
                when[(r, s)] = max([0] + [when[m] + 1 for m in before] + [when[m] for m in need])
            if len(later) == len(todo):
                raise RuntimeError("committed moves wait on each other")   # the cut rules this out
            todo = later
        length = max((t + 1 for t in when.values()), default=0)
        out = {}
        for r, steps in left.items():
            path = [self.pos[r]]
            for q in steps:
                path += [path[-1]] * (when[(r, q)] + 1 - len(path)) + [at(paths[r], q + 1)]
            out[r] = path + [path[-1]] * (length + 1 - len(path))
        return out, length

    def _cut_prefix_free(self, cut: _Cut) -> bool:
        if cut.ks is None:
            return self._prefix_free(cut.k)
        for r, p in self.plan_paths.items():
            start = self._committed(r)
            if any(at(p, t) in self.blocked for t in range(start + 1, cut.ks[r] + 1)):
                return False
        return True

    def _cost_from_ks(self, ks) -> int:
        total = 0
        for r, p in self.plan_paths.items():
            last = len(p) - 1
            while last > 0 and p[last] == p[last - 1]:
                last -= 1
            total += max(0, last - ks[r])
        return total

    def _prefix_free(self, k: int) -> bool:
        for r, p in self.plan_paths.items():
            start = self._committed(r)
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
        avoid = cut.avoid or {}
        agents = [Agent(r, cut.config[r], cut.goals[r], avoid.get(r, frozenset())) for r in sorted(cut.config)]
        self._job_id += 1
        if _is_async(self.planner):
            self.planner.submit(self._job_id, grid, agents)
            self._pending = (self._job_id, cut)
            return None
        key = (cut.map_version, tuple(sorted(cut.goals.items())), tuple(sorted(cut.config.items())),
               tuple(sorted(avoid.items())))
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
            if cut.avoid:                                          # no plan fits the forecast: treat the obstacle
                self._reactive_until = self.tick_no + REACTIVE_TICKS   # as blocked cells for a while
                self._use_obstacles()
                self._cut, self.limit = None, None
                if self.plan_paths is not None:
                    self._invalidate()
                return False, "planning", "no plan fits the forecast: planning around where the obstacle is now"
            return False, ("planning" if r.status == "timeout" else "no plan"), r.message or r.status
        own = plan_problems(r.paths, cut.config, cut.goals, self.rows, self.cols, set(cut.blocked))
        if own:
            self.rejected_plans += 1
            if cut.improving:
                self._cut, self.limit, self._try_improve = None, None, False
                return False, "rejected", own[0]
            return False, "rejected", own[0]
        now = plan_problems(r.paths, cut.config, goals, self.rows, self.cols, self.blocked)
        if now or (cut.k is not None and not self._cut_prefix_free(cut)):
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
        elif cut.ks is not None:
            todo, _ = self._retimed(cut.ks)
            self.plan_paths = {rid: todo[rid] + list(new[1:]) for rid, new in r.paths.items()}
            self.progress = {rid: 0 for rid in self.pos}
            self.moving = {rid: (0, left, to) for rid, (_, left, to) in self.moving.items()}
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
        self._waited = {}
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
            if r in self._landed or (left <= 1 and r not in self.external):
                self._landed.discard(r)
                del self.moving[r]
                self.pos[r] = to
                self.progress[r] = k + 1
                arrived_now.append(r)
            else:
                self.moving[r] = (k, max(1, left - 1), to)
        for r in sorted(self._deferred):
            if r not in self.moving:
                self._move_now(r, self._deferred.pop(r))            # refused if the cell was taken meanwhile
        cells = {c: r for r, occ in self.occupied().items() for c in occ}
        started, held, waiting = [], [], []
        for r in sorted(self.pos):
            stalled = self.stall.get(r, 0) > 0 or r in self.halted
            if self.stall.get(r, 0) > 0:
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
                self.waiting_ticks += 1
                continue
            if stalled:
                held.append(r)
                continue
            to = p[k + 1]
            if self.forecast:
                planned = (k - self.progress[r]) * self.speeds[r]
                if self._waited.get(r, 0) < planned and self._meets(r, False):
                    self._waited[r] = self._waited.get(r, 0) + 1    # a planned wait that still has a reason
                    waiting.append(r)
                    self.yields += 1
                    continue
                if not self._way_clear(r, to, self.tick_no):
                    waiting.append(r)                               # right of way
                    self.yields += 1
                    continue
            if any(self.progress[j] < n for j, n in self.deps.get((r, k), {}).items()):
                waiting.append(r)
                continue
            # Per-move shield, independent of the plan: next cell adjacent, free, unoccupied.
            if (abs(to[0] - self.pos[r][0]) + abs(to[1] - self.pos[r][1]) != 1 or to in self.blocked
                    or to in self.passing or to in self.no_entry or not self._inside(to) or cells.get(to, r) != r):
                held.append(r)
                continue
            self.moving[r] = (k, self.speeds[r], to)
            self._waited.pop(r, None)
            cells[to] = r
            started.append(r)

        if started or arrived_now or self.moving or self.limit is not None or self._pending or self.stall \
                or self.plan_paths is None or self.arrived or self.forecast or self.halted:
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
                   horizon=rec["horizon"], cut=rec.get("cut", "shared"))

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
