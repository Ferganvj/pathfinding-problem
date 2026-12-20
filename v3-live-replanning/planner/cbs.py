"""Conflict-Based Search with a hard time limit and no rotation cycles.

Conflicts:
- vertex: two robots in one cell at the same time.
- cycle: in one step, robots move in a closed loop, each into the cell the next
  one is leaving. Two robots swapping cells is the shortest such loop. Longer
  loops ("rotations", e.g. four robots circling a 2x2 block) are legal for plain
  CBS, but a dependency-graph executor deadlocks on them (Hönig et al. 2019), so
  v3 treats them as conflicts too. Following a robot into the cell it is leaving,
  without closing a loop, stays allowed.

Branching on a cycle of n robots makes n children; child i forbids robot i's
move in that step. Any plan without this cycle breaks at least one of the moves,
so it lies in some child, and the search stays complete.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from .astar import space_time_astar
from .grid import Cell, Grid, distances_to

Path = List[Cell]


@dataclass(frozen=True)
class Agent:
    id: str
    start: Cell
    goal: Cell


@dataclass(frozen=True)
class Conflict:
    kind: str                       # "vertex" | "cycle"
    agents: Tuple[str, ...]
    time: int
    cell: Optional[Cell] = None     # vertex conflicts only


@dataclass
class PlanResult:
    status: str                     # "solved" | "timeout" | "no_solution" | "unreachable" | "invalid"
    paths: Optional[Dict[str, Path]] = None
    cost: Optional[int] = None      # sum of arrival times
    message: str = ""
    nodes_expanded: int = 0
    nodes_generated: int = 0
    conflicts_resolved: int = 0
    low_level_expansions: int = 0
    elapsed_ms: float = 0.0


def at(path: Path, t: int) -> Cell:
    """Position at time t; a robot stays on its goal after arriving."""
    return path[t] if t < len(path) else path[-1]


def arrival_time(path: Path) -> int:
    last = len(path) - 1
    while last > 0 and path[last] == path[last - 1]:
        last -= 1
    return last


def find_conflict(paths: Dict[str, Path], ids: Sequence[str] | None = None) -> Optional[Conflict]:
    """First conflict in time order, or None."""
    ids = list(ids if ids is not None else paths)
    horizon = max(len(p) for p in paths.values())
    for t in range(horizon):
        occupant: Dict[Cell, str] = {}
        for a in ids:
            c = at(paths[a], t)
            if c in occupant:
                return Conflict("vertex", (occupant[c], a), t, c)
            occupant[c] = a
        if t + 1 >= horizon:
            break
        # successor[a] = b: a moves into the cell b is leaving in this step.
        successor: Dict[str, str] = {}
        for a in ids:
            nxt = at(paths[a], t + 1)
            if nxt == at(paths[a], t):
                continue
            b = occupant.get(nxt)
            if b is not None and at(paths[b], t + 1) != nxt:
                successor[a] = b
        cycle = _first_cycle(successor, ids)
        if cycle:
            return Conflict("cycle", cycle, t)
    return None


def _first_cycle(successor: Dict[str, str], ids: Sequence[str]) -> Optional[Tuple[str, ...]]:
    done = set()
    for a in ids:
        walk: List[str] = []
        pos: Dict[str, int] = {}
        cur: Optional[str] = a
        while cur is not None and cur not in done and cur not in pos:
            pos[cur] = len(walk)
            walk.append(cur)
            cur = successor.get(cur)
        if cur is not None and cur in pos:
            return tuple(walk[pos[cur]:])
        done.update(walk)
    return None


@dataclass(order=True)
class _Node:
    cost: int
    order: int
    paths: Dict[str, Path] = field(compare=False)
    # per robot: (vertex constraints, edge constraints)
    constraints: Dict[str, Tuple[FrozenSet, FrozenSet]] = field(compare=False)


def solve(grid: Grid, agents: Sequence[Agent], time_limit_s: float, forbid_rotations: bool = True) -> PlanResult:
    """Plan collision-free paths for all robots, or report why not, within the time limit.

    `forbid_rotations=False` reproduces plain CBS (only swaps count as cycle
    conflicts); it exists for tests and comparisons.
    """
    t0 = time.monotonic()
    deadline = t0 + time_limit_s
    res = PlanResult(status="timeout")

    def finish(status: str, message: str = "") -> PlanResult:
        res.status = status
        res.message = message
        res.elapsed_ms = (time.monotonic() - t0) * 1000
        return res

    problem = _precheck(grid, agents)
    if problem:
        return finish(*problem)

    ids = [a.id for a in agents]
    by_id = {a.id: a for a in agents}
    dists = {a.id: distances_to(grid, a.goal) for a in agents}
    empty = (frozenset(), frozenset())

    root_paths: Dict[str, Path] = {}
    for a in agents:
        r = space_time_astar(a.start, a.goal, dists[a.id], deadline=deadline)
        res.low_level_expansions += r.expansions
        if r.status == "timeout":
            return finish("timeout")
        root_paths[a.id] = r.path  # precheck guarantees a path exists

    order = 0
    heap = [_Node(sum(arrival_time(p) for p in root_paths.values()), order, root_paths, {})]
    res.nodes_generated = 1

    while heap:
        if time.monotonic() > deadline:
            return finish("timeout")
        node = heapq.heappop(heap)
        res.nodes_expanded += 1
        conflict = _conflict(node.paths, ids, forbid_rotations)
        if conflict is None:
            res.paths = node.paths
            res.cost = node.cost
            return finish("solved")

        res.conflicts_resolved += 1
        for agent_id, vertex_add, edge_add in _branches(conflict, node.paths):
            vertex, edge = node.constraints.get(agent_id, empty)
            vertex = vertex | vertex_add
            edge = edge | edge_add
            a = by_id[agent_id]
            r = space_time_astar(a.start, a.goal, dists[agent_id], vertex, edge, deadline)
            res.low_level_expansions += r.expansions
            if r.status == "timeout":
                return finish("timeout")
            if r.path is None:
                continue
            paths = dict(node.paths)
            paths[agent_id] = r.path
            constraints = dict(node.constraints)
            constraints[agent_id] = (vertex, edge)
            order += 1
            cost = node.cost - arrival_time(node.paths[agent_id]) + arrival_time(r.path)
            heapq.heappush(heap, _Node(cost, order, paths, constraints))
            res.nodes_generated += 1

    return finish("no_solution", "every branch of the search was ruled out")


def _conflict(paths, ids, forbid_rotations):
    c = find_conflict(paths, ids)
    if c is not None and c.kind == "cycle" and len(c.agents) > 2 and not forbid_rotations:
        # Plain CBS: rotations are allowed. Look for other conflicts by ignoring them.
        return _first_non_rotation_conflict(paths, ids)
    return c


def _first_non_rotation_conflict(paths, ids):
    """Slow path used only when rotations are allowed (tests and comparisons)."""
    horizon = max(len(p) for p in paths.values())
    for t in range(horizon):
        occupant = {}
        for a in ids:
            c = at(paths[a], t)
            if c in occupant:
                return Conflict("vertex", (occupant[c], a), t, c)
            occupant[c] = a
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                pa, pb = paths[a], paths[b]
                if at(pa, t) != at(pa, t + 1) and at(pa, t) == at(pb, t + 1) and at(pb, t) == at(pa, t + 1):
                    return Conflict("cycle", (a, b), t)
    return None


def _branches(conflict: Conflict, paths: Dict[str, Path]):
    t = conflict.time
    if conflict.kind == "vertex":
        for a in conflict.agents:
            yield a, frozenset({(conflict.cell, t)}), frozenset()
    else:
        for a in conflict.agents:
            move = (at(paths[a], t), at(paths[a], t + 1), t)
            yield a, frozenset(), frozenset({move})


def _precheck(grid: Grid, agents: Sequence[Agent]):
    """Cheap checks that make the search pointless; returns (status, message) or None."""
    seen_start: Dict[Cell, str] = {}
    seen_goal: Dict[Cell, str] = {}
    for a in agents:
        for cell, seen, what in ((a.start, seen_start, "start"), (a.goal, seen_goal, "goal")):
            if not grid.is_free(cell):
                return "invalid", f"{a.id}'s {what} {cell} is not a free cell"
            if cell in seen:
                return "invalid", f"{a.id} and {seen[cell]} share the {what} {cell}"
            seen[cell] = a.id
    for a in agents:
        if a.start not in distances_to(grid, a.goal):
            return "unreachable", f"{a.id}'s goal {a.goal} can't be reached from {a.start}"
    return None
