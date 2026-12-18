"""SimulatorAPI — in-memory REST-like router for the CBS simulator."""
from __future__ import annotations
import random
import time
from typing import Any, Callable, List, Optional

from .types import (
    Agent, Cell, LogEntry, MetricsSnapshot, SimConfig, Solution,
)
from .grid import Grid, make_grid, is_free, cell_key, eq_cell, reachable_from
from .congestion import CongestionField, make_congestion, run_predictive_model
from .cbs import CBSResult, solve_cbs


# Muted agent colours, checked for colour-blind separation and 3:1 contrast on white.
# Past eight agents the colours repeat; the agent ID on each marker keeps them distinct.
PALETTE = [
    "#2563b8", "#d0611a", "#0a9384", "#b07f0a",
    "#8645b8", "#3f8f22", "#5a4fd0", "#c03a32",
]


class ApiResponse:
    def __init__(self, status: int, data: Any, duration_ms: float) -> None:
        self.status = status
        self.data = data
        self.duration_ms = duration_ms


class ApiCall:
    def __init__(self, id: int, method: str, path: str, status: int,
                 duration_ms: float, at: float) -> None:
        self.id = id
        self.method = method
        self.path = path
        self.status = status
        self.duration_ms = duration_ms
        self.at = at


def _make_agent(idx: int, agent_id: str, grid: Grid, taken: set) -> Agent:
    free: List[Cell] = []
    for y in range(grid.rows):
        for x in range(grid.cols):
            c = Cell(x, y)
            if is_free(grid, c) and cell_key(c) not in taken:
                free.append(c)
    if len(free) < 2:
        return Agent(
            id=agent_id, label=f"Agent {idx + 1}",
            color=PALETTE[idx % len(PALETTE)],
            start=Cell(0, 0), goal=Cell(grid.cols - 1, grid.rows - 1),
        )
    start = random.choice(free)
    taken.add(cell_key(start))
    goal = random.choice(free)
    best_d = -1
    for _ in range(12):
        cand = random.choice(free)
        if cell_key(cand) in taken:
            continue
        d = abs(cand.x - start.x) + abs(cand.y - start.y)
        if d > best_d:
            best_d = d
            goal = cand
    taken.add(cell_key(goal))
    return Agent(
        id=agent_id, label=f"Agent {idx + 1}",
        color=PALETTE[idx % len(PALETTE)],
        start=start, goal=goal,
    )


def _clamp_cell(c: Cell, cols: int, rows: int) -> Cell:
    return Cell(max(0, min(cols - 1, c.x)), max(0, min(rows - 1, c.y)))


class SimulatorAPI:
    """Stateful simulator with a small REST-like surface, exposed via `request()`."""

    def __init__(self) -> None:
        self._agent_counter = 0
        self._log_counter = 0
        self._api_call_counter = 0
        self._listeners: List[Callable[[], None]] = []

        self.config = SimConfig()
        self.grid = make_grid(self.config.rows, self.config.cols, self.config.obstacle_density)
        self.congestion = make_congestion(
            self.config.rows, self.config.cols, self.config.prediction_horizon,
        )
        self.agents: List[Agent] = []
        self.solution: Optional[Solution] = None
        self.last_result: Optional[CBSResult] = None
        self.logs: List[LogEntry] = []
        self.metrics = MetricsSnapshot()
        self.tick = 0
        self.running = False
        self.api_calls: List[ApiCall] = []
        self.plan_error: Optional[str] = None

        self._seed_agents(4)
        self._log("info", "Simulator booted. Ready to plan.")

    # ----- Pub/sub -----
    def subscribe(self, fn: Callable[[], None]) -> Callable[[], None]:
        self._listeners.append(fn)

        def unsubscribe() -> None:
            if fn in self._listeners:
                self._listeners.remove(fn)

        return unsubscribe

    def _emit(self) -> None:
        for fn in list(self._listeners):
            try:
                fn()
            except Exception:
                pass

    # ----- Bookkeeping -----
    def _next_agent_id(self) -> str:
        self._agent_counter += 1
        return f"A{self._agent_counter}"

    def _log(self, level: str, message: str) -> None:
        self._log_counter += 1
        e = LogEntry(id=self._log_counter, time=time.time() * 1000, level=level, message=message)
        self.logs = (self.logs + [e])[-300:]

    def _record(self, method: str, path: str, status: int, duration_ms: float) -> None:
        self._api_call_counter += 1
        c = ApiCall(self._api_call_counter, method, path, status, duration_ms, time.time() * 1000)
        self.api_calls = (self.api_calls + [c])[-200:]

    # ----- REST-like router -----
    def request(self, method: str, path: str, body: Any = None) -> ApiResponse:
        t0 = time.perf_counter()
        status = 200
        data: Any = None
        try:
            data = self._route(method, path, body)
        except ValueError as ex:
            status = 400
            data = {"error": str(ex)}
        except Exception as ex:
            status = 500
            data = {"error": str(ex)}
        duration_ms = (time.perf_counter() - t0) * 1000
        self._record(method, path, status, duration_ms)
        self._emit()
        return ApiResponse(status, data, duration_ms)

    def _route(self, method: str, path: str, body: Any) -> Any:
        if method == "GET":
            if path == "/state":      return self
            if path == "/agents":     return self.agents
            if path == "/metrics":    return self.metrics
            if path == "/solution":   return self.solution
            if path == "/congestion": return self.congestion
        if method == "POST":
            if path == "/agents":          return self._add_agent()
            if path == "/agents/shuffle":
                self._shuffle_agents((body or {}).get("count"))
                return self.agents
            if path == "/grid":
                self._regenerate_grid(body, reseed=True)
                return self.grid
            if path == "/plan":            return self._solve()
            if path == "/sim/start":       self._start();   return {"running": True}
            if path == "/sim/stop":        self._stop();    return {"running": False}
            if path == "/sim/reset":       self._reset();   return {"ok": True}
            if path == "/sim/tick":        self._advance(); return {"tick": self.tick}
            if path == "/predict":         self._run_prediction(); return {"tick": self.tick}
        if method == "PUT":
            if path == "/config":
                self._update_config(body or {})
                return self.config
            if path.startswith("/agents/"):
                aid = path[len("/agents/"):]
                self._update_agent(aid, body or {})
                return next((a for a in self.agents if a.id == aid), None)
        if method == "DELETE":
            if path.startswith("/agents/"):
                aid = path[len("/agents/"):]
                self._remove_agent(aid)
                return {"ok": True, "id": aid}
        raise ValueError(f"No route {method} {path}")

    # ----- Actions -----
    def _seed_agents(self, n: int) -> None:
        taken: set = set()
        agents: List[Agent] = []
        for i in range(n):
            agents.append(_make_agent(i, self._next_agent_id(), self.grid, taken))
        self.agents = agents
        self.solution = None

    def _add_agent(self) -> Agent:
        taken: set = set()
        for a in self.agents:
            taken.add(cell_key(a.start))
            taken.add(cell_key(a.goal))
        agent = _make_agent(len(self.agents), self._next_agent_id(), self.grid, taken)
        self.agents = self.agents + [agent]
        self._log("info", f"POST /agents -> {agent.id} added")
        return agent

    def _remove_agent(self, agent_id: str) -> None:
        self.agents = [a for a in self.agents if a.id != agent_id]
        if self.solution and agent_id in self.solution:
            new_sol = dict(self.solution)
            new_sol.pop(agent_id, None)
            self.solution = new_sol
        self._log("info", f"DELETE /agents/{agent_id}")

    def _update_agent(self, agent_id: str, patch: dict) -> None:
        for field in ("start", "goal"):
            if field not in patch:
                continue
            cell = patch[field]
            if not (0 <= cell.x < self.grid.cols and 0 <= cell.y < self.grid.rows):
                raise ValueError(f"({cell.x},{cell.y}) is outside the grid")
            for other in self.agents:
                if other.id == agent_id:
                    continue
                if eq_cell(getattr(other, field), cell):
                    raise ValueError(f"({cell.x},{cell.y}) is already {other.id}'s {field}")
            # Clearing an obstacle never disconnects the map, so every cell stays reachable.
            self.grid.obstacles.discard(cell_key(cell))
        if "start" in patch or "goal" in patch:
            self.solution = None
            self.tick = 0
            self.running = False
            self.plan_error = None
        new_agents: List[Agent] = []
        for a in self.agents:
            if a.id == agent_id:
                new_agents.append(Agent(
                    id=a.id, label=a.label, color=a.color,
                    start=patch.get("start", a.start),
                    goal=patch.get("goal", a.goal),
                    priority=patch.get("priority", a.priority),
                ))
            else:
                new_agents.append(a)
        self.agents = new_agents

    def _shuffle_agents(self, count: Optional[int] = None) -> None:
        n = count if count is not None else len(self.agents)
        self._agent_counter = 0
        self._seed_agents(n)
        self._log("info", f"Reseeded {n} agents")

    def _regenerate_grid(self, patch: Optional[dict] = None, reseed: bool = False) -> None:
        if patch:
            for k, v in patch.items():
                if hasattr(self.config, k):
                    setattr(self.config, k, v)
        c = self.config
        self.grid = make_grid(c.rows, c.cols, c.obstacle_density, random.randint(0, 10**6))
        self.congestion = make_congestion(
            c.rows, c.cols, c.prediction_horizon, random.randint(0, 10**6),
        )
        if reseed:
            self._shuffle_agents(len(self.agents))
        else:
            self.agents = [
                Agent(
                    id=a.id, label=a.label, color=a.color,
                    start=_clamp_cell(a.start, c.cols, c.rows),
                    goal=_clamp_cell(a.goal, c.cols, c.rows),
                    priority=a.priority,
                )
                for a in self.agents
            ]
            for a in self.agents:
                self.grid.obstacles.discard(cell_key(a.start))
                self.grid.obstacles.discard(cell_key(a.goal))
        self.solution = None
        self.tick = 0
        self._log(
            "info",
            f"POST /grid -> {c.rows}x{c.cols}{' (reseeded)' if reseed else ''}",
        )

    def _update_config(self, patch: dict) -> None:
        for k, v in patch.items():
            if hasattr(self.config, k):
                setattr(self.config, k, v)
        if any(k in patch for k in ("rows", "cols", "obstacle_density", "prediction_horizon")):
            self._regenerate_grid()

    def _solve(self) -> Optional[CBSResult]:
        if not self.agents:
            self._log("warn", "No agents to plan for")
            return None
        problem = self._precheck()
        if problem:
            self.plan_error = problem
            self.solution = None
            self.last_result = None
            self.metrics = MetricsSnapshot()
            self.tick = 0
            self._log("warn", f"POST /plan refused: {problem}")
            return None
        self.plan_error = None
        c = self.config
        self._log("info", f"POST /plan -> CBS over {len(self.agents)} agents")
        weight = (
            c.congestion_weight
            if c.congestion_mode == "predictive"
            else c.congestion_weight * 0.5
            if c.congestion_mode == "static"
            else 0.0
        )
        cong = None if c.congestion_mode == "off" else self.congestion
        result = solve_cbs(
            self.grid, self.agents, cong, weight,
            max_nodes=240, max_time_ms=3500,
            max_t=max(60, c.rows * c.cols),
        )
        self.last_result = result
        self.solution = result.solution
        self.tick = 0

        for node in result.tree:
            if node.parent_id is None:
                self._log(
                    "solve",
                    f"CT root #{node.id} cost={_fmt_cost(node.cost)} "
                    f"conflict={_describe_conflict(node.conflict)}",
                )
            elif node.added_constraint:
                ac = node.added_constraint
                if ac.kind == "vertex":
                    desc = f"vertex {ac.agent_id}@({ac.cell.x},{ac.cell.y})t={ac.time}"
                else:
                    desc = (
                        f"edge {ac.agent_id} ({ac.from_cell.x},{ac.from_cell.y})"
                        f"->({ac.to_cell.x},{ac.to_cell.y})t={ac.time}"
                    )
                tag = " [infeasible]" if node.status == "pruned" else ""
                self._log(
                    "constraint",
                    f"CT #{node.id} <-#{node.parent_id} +{desc} cost={_fmt_cost(node.cost)}{tag}",
                )
            if node.conflict and node.status == "expanded":
                self._log("conflict", f"CT #{node.id} conflict {_describe_conflict(node.conflict)}")

        self.metrics = MetricsSnapshot(
            total_cost=result.total_cost,
            conflicts_detected=result.conflicts_detected,
            conflicts_resolved=result.conflicts_resolved,
            ct_nodes_expanded=result.ct_nodes_expanded,
            low_level_expansions=result.low_level_expansions,
            computation_ms=result.computation_ms,
            makespan=_makespan_of(result.solution),
            flowtime=_flowtime_of(result.solution),
            last_solve_at=time.time() * 1000,
        )

        if result.solution:
            self._log(
                "solve",
                f"Solved in {result.computation_ms:.1f}ms "
                f"cost={_fmt_cost(result.total_cost)} nodes={result.ct_nodes_expanded}",
            )
        else:
            self._log("warn", f"No solution within budget. Tree={len(result.tree)}")
        return result

    def _precheck(self) -> Optional[str]:
        """Problems CBS can't solve, found in milliseconds instead of a full search."""
        for field in ("start", "goal"):
            seen: dict = {}
            for a in self.agents:
                k = cell_key(getattr(a, field))
                if k in seen:
                    return f"{seen[k]} and {a.id} share the same {field} cell"
                seen[k] = a.id
        for a in self.agents:
            if not is_free(self.grid, a.start):
                return f"{a.id}'s start is on an obstacle"
            if (a.goal.x, a.goal.y) not in reachable_from(self.grid, a.start):
                return f"{a.id}'s goal can't be reached from its start (walled off)"
        return None

    def _start(self) -> None:
        if self.running:
            return
        if self.solution is None:
            self._solve()
        if self.solution is None:
            return
        self.running = True
        self._log("info", "POST /sim/start")

    def _stop(self) -> None:
        self.running = False
        self._log("info", "POST /sim/stop")

    def _reset(self) -> None:
        self.tick = 0
        self.running = False
        self._log("info", "POST /sim/reset")

    def _advance(self) -> None:
        self.tick += 1
        if self.config.congestion_mode != "off":
            run_predictive_model(self.congestion, self.tick)
        if self.solution and _all_at_goal(self.solution, self.tick):
            self.running = False
            self._log("info", "All agents reached their goals")

    def _run_prediction(self) -> None:
        if self.config.congestion_mode == "off":
            return
        run_predictive_model(self.congestion, self.tick)
        self._log("ml", f"predictor: refreshed congestion field at t={self.tick}")


# ----- Formatting / helpers -----
def _fmt_cost(c: float) -> str:
    if c == float("inf") or c != c:  # inf or NaN
        return "inf"
    return f"{c:.1f}"


def _describe_conflict(c) -> str:
    if c is None:
        return "none"
    if c.kind == "vertex":
        return f"vertex({c.a}/{c.b}@({c.cell.x},{c.cell.y})t={c.time})"
    return (
        f"edge({c.a}/{c.b} ({c.from_cell.x},{c.from_cell.y})"
        f"<->({c.to_cell.x},{c.to_cell.y})t={c.time})"
    )


def _makespan_of(sol) -> int:
    if not sol:
        return 0
    m = 0
    for p in sol.values():
        if not p:
            continue
        last = len(p) - 1
        while last > 0 and eq_cell(p[last], p[last - 1]):
            last -= 1
        if last > m:
            m = last
    return m


def _flowtime_of(sol) -> int:
    if not sol:
        return 0
    s = 0
    for p in sol.values():
        if not p:
            continue
        last = len(p) - 1
        while last > 0 and eq_cell(p[last], p[last - 1]):
            last -= 1
        s += last
    return s


def _all_at_goal(sol, t: int) -> bool:
    for p in sol.values():
        if not p:
            continue
        last = len(p) - 1
        while last > 0 and eq_cell(p[last], p[last - 1]):
            last -= 1
        if t < last:
            return False
    return True
