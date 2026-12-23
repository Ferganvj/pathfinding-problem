"""Conflict-Based Search with a hard time limit and no rotation cycles.

Conflicts:
- vertex: two robots in one cell at the same time.
- target: a vertex conflict where one robot is already parked on its goal for
  good, and another passes through that cell later.
- cycle: in one step, robots move in a closed loop, each into the cell the next
  one is leaving. Two robots swapping cells is the shortest such loop. Longer
  loops ("rotations", e.g. four robots circling a 2x2 block) are legal for plain
  CBS, but a dependency-graph executor deadlocks on them (Hönig et al. 2019), so
  v3 treats them as conflicts too. Following a robot into the cell it is leaving,
  without closing a loop, stays allowed.

Branching keeps the search complete: every valid plan lies in at least one child.
- vertex: one robot or the other may not be in the cell at that time.
- target (Li et al. 2020): either the parked robot arrives later than t, or the
  other robot never enters that cell from t on.
- cycle of n robots: n children; child i forbids robot i's move in that step.

Speed-ups (M1 part 2), each can be switched off for comparisons:
- `prioritize`: split on cardinal conflicts first (Boyarski et al. 2015), found
  with MDDs; then semi-cardinal, then the rest.
- `targets`: target reasoning as above.
- `tiebreak`: among nodes of equal cost, expand the one with fewer conflicts.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from .astar import space_time_astar
from .grid import Cell, Grid, distances_to
from .mdd import build_mdd, forced_at

Path = List[Cell]


@dataclass(frozen=True)
class Agent:
    id: str
    start: Cell
    goal: Cell
    # (cell, t) pairs this robot must stay out of: where a moving obstacle is forecast
    # to be (M5b). Per robot, because robots of different speeds reach step t at
    # different times.
    avoid: FrozenSet[Tuple[Cell, int]] = frozenset()


@dataclass(frozen=True)
class Conflict:
    kind: str                       # "vertex" | "target" | "cycle"
    agents: Tuple[str, ...]         # target: (mover, parked)
    time: int
    cell: Optional[Cell] = None     # vertex and target conflicts


@dataclass(frozen=True)
class AgentConstraints:
    vertex: FrozenSet[Tuple[Cell, int]] = frozenset()
    edge: FrozenSet[Tuple[Cell, Cell, int]] = frozenset()
    avoid_from: Tuple[Tuple[Cell, int], ...] = ()
    min_arrival: int = 0

    def avoid_map(self) -> Dict[Cell, int]:
        m: Dict[Cell, int] = {}
        for c, t in self.avoid_from:
            m[c] = min(t, m.get(c, t))
        return m


NO_CONSTRAINTS = AgentConstraints()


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
    planner: str = "CBS"            # which planner produced this result


def at(path: Path, t: int) -> Cell:
    """Position at time t; a robot stays on its goal after arriving."""
    return path[t] if t < len(path) else path[-1]


def arrival_time(path: Path) -> int:
    last = len(path) - 1
    while last > 0 and path[last] == path[last - 1]:
        last -= 1
    return last


# --- conflict detection ---------------------------------------------------------

def find_all_conflicts(paths: Dict[str, Path], ids: Sequence[str] | None = None,
                       rotations: bool = True, goals: Dict[str, Cell] | None = None) -> List[Conflict]:
    """All conflicts, in time order. With `goals`, vertex conflicts with a parked robot become target conflicts."""
    ids = list(ids if ids is not None else paths)
    horizon = max(len(p) for p in paths.values())
    found: List[Conflict] = []
    for t in range(horizon):
        occupants: Dict[Cell, List[str]] = {}
        for a in ids:
            occupants.setdefault(at(paths[a], t), []).append(a)
        for cell, robots in occupants.items():
            for i, a in enumerate(robots):
                for b in robots[i + 1:]:
                    found.append(_vertex_or_target(a, b, cell, t, paths, goals))
        if t + 1 >= horizon:
            break
        # successor[a] = b: a moves into the cell b is leaving in this step.
        successor: Dict[str, str] = {}
        for a in ids:
            nxt = at(paths[a], t + 1)
            if nxt == at(paths[a], t):
                continue
            for b in occupants.get(nxt, ()):
                if b != a and at(paths[b], t + 1) != nxt:
                    successor[a] = b
        for cycle in _cycles(successor, ids):
            if rotations or len(cycle) == 2:
                found.append(Conflict("cycle", cycle, t))
    return found


def find_conflict(paths: Dict[str, Path], ids: Sequence[str] | None = None) -> Optional[Conflict]:
    """First conflict in time order, or None."""
    conflicts = find_all_conflicts(paths, ids)
    return conflicts[0] if conflicts else None


def _vertex_or_target(a, b, cell, t, paths, goals) -> Conflict:
    if goals is not None:
        for mover, parked in ((a, b), (b, a)):
            if goals[parked] == cell and t >= len(paths[parked]) - 1:
                return Conflict("target", (mover, parked), t, cell)
    return Conflict("vertex", (a, b), t, cell)


def _cycles(successor: Dict[str, str], ids: Sequence[str]) -> List[Tuple[str, ...]]:
    done = set()
    cycles = []
    for a in ids:
        walk: List[str] = []
        pos: Dict[str, int] = {}
        cur: Optional[str] = a
        while cur is not None and cur not in done and cur not in pos:
            pos[cur] = len(walk)
            walk.append(cur)
            cur = successor.get(cur)
        if cur is not None and cur in pos:
            cycles.append(tuple(walk[pos[cur]:]))
        done.update(walk)
    return cycles


# --- search ---------------------------------------------------------------------

@dataclass(order=True)
class _Node:
    cost: int
    n_conflicts: int
    order: int
    paths: Dict[str, Path] = field(compare=False)
    constraints: Dict[str, AgentConstraints] = field(compare=False)
    conflicts: List[Conflict] = field(compare=False)
    mdds: Dict[str, list] = field(compare=False, default_factory=dict)


def solve(grid: Grid, agents: Sequence[Agent], time_limit_s: float, forbid_rotations: bool = True,
          prioritize: bool = True, targets: bool = True, tiebreak: bool = True,
          max_nodes: Optional[int] = None) -> PlanResult:
    """Plan collision-free paths for all robots, or report why not, within the time limit.

    `forbid_rotations=False` reproduces plain CBS (only swaps count as cycle
    conflicts). The other switches turn the M1 part 2 speed-ups off; both exist
    for tests and comparisons. `max_nodes` caps the search by node count as well
    as time, which makes results independent of machine speed (used in tests).
    """
    t0 = time.monotonic()
    deadline = t0 + time_limit_s
    res = PlanResult(status="timeout")

    def finish(status: str, message: str = "") -> PlanResult:
        res.status = status
        res.message = message
        res.elapsed_ms = (time.monotonic() - t0) * 1000
        return res

    dists: Dict[str, Dict[Cell, int]] = {}
    problem = _precheck(grid, agents, dists)
    if problem:
        return finish(*problem)

    ids = [a.id for a in agents]
    by_id = {a.id: a for a in agents}
    goals = {a.id: a.goal for a in agents} if targets else None

    def conflicts_of(paths):
        return find_all_conflicts(paths, ids, rotations=forbid_rotations, goals=goals)

    root_paths: Dict[str, Path] = {}
    for a in agents:
        r = space_time_astar(a.start, a.goal, dists[a.id], a.avoid, deadline=deadline)
        res.low_level_expansions += r.expansions
        if r.status == "timeout":
            return finish("timeout")
        if r.path is None:         # only possible with `avoid`: the precheck found a path without it
            return finish("no_solution", f"{a.id} can't stay clear of the moving obstacles")
        root_paths[a.id] = r.path

    order = 0
    root_conflicts = conflicts_of(root_paths)
    heap = [_Node(sum(arrival_time(p) for p in root_paths.values()),
                  len(root_conflicts) if tiebreak else 0, order, root_paths,
                  {a.id: AgentConstraints(vertex=a.avoid) for a in agents if a.avoid}, root_conflicts)]
    res.nodes_generated = 1

    while heap:
        if time.monotonic() > deadline or max_nodes is not None and res.nodes_expanded >= max_nodes:
            return finish("timeout")
        node = heapq.heappop(heap)
        res.nodes_expanded += 1
        if not node.conflicts:
            res.paths = node.paths
            res.cost = node.cost
            return finish("solved")

        if prioritize:
            conflict = _choose(node, by_id, dists, deadline)
        else:
            conflict = node.conflicts[0]
        res.conflicts_resolved += 1

        for agent_id, cons in _branches(conflict, node):
            a = by_id[agent_id]
            r = space_time_astar(a.start, a.goal, dists[agent_id], cons.vertex, cons.edge, deadline,
                                 cons.avoid_map(), cons.min_arrival)
            res.low_level_expansions += r.expansions
            if r.status == "timeout":
                return finish("timeout")
            if r.path is None:
                continue
            paths = dict(node.paths)
            paths[agent_id] = r.path
            constraints = dict(node.constraints)
            constraints[agent_id] = cons
            mdds = {k: v for k, v in node.mdds.items() if k != agent_id}
            conflicts = conflicts_of(paths)
            order += 1
            cost = node.cost - arrival_time(node.paths[agent_id]) + arrival_time(r.path)
            heapq.heappush(heap, _Node(cost, len(conflicts) if tiebreak else 0, order,
                                       paths, constraints, conflicts, mdds))
            res.nodes_generated += 1

    return finish("no_solution", "every branch of the search was ruled out")


def _mdd(node: _Node, agent_id: str, by_id, dists):
    levels = node.mdds.get(agent_id)
    if levels is None:
        a = by_id[agent_id]
        c = node.constraints.get(agent_id, NO_CONSTRAINTS)
        levels = build_mdd(a.start, a.goal, len(node.paths[agent_id]) - 1, dists[agent_id],
                           c.vertex, c.edge, c.avoid_map())
        node.mdds[agent_id] = levels
    return levels


def _choose(node: _Node, by_id, dists, deadline: float) -> Conflict:
    """Cardinal conflicts first, then semi-cardinal, then the rest; earliest first within each.

    Building MDDs takes time, so this stops classifying at the deadline and
    returns the best conflict found so far.
    """
    best, best_key = node.conflicts[0], None
    for c in node.conflicts:
        if best_key is not None and time.monotonic() > deadline:
            break
        forced = [_forced(node, c, i, by_id, dists) for i in range(len(c.agents))]
        rank = 0 if all(forced) else 1 if any(forced) else 2
        key = (rank, c.time)
        if best_key is None or key < best_key:
            best, best_key = c, key
            if key == (0, node.conflicts[0].time):
                break                          # can't do better than the earliest cardinal conflict
    return best


def _forced(node, c: Conflict, i: int, by_id, dists) -> bool:
    """Would every branch for this robot make its path longer?"""
    agent_id = c.agents[i]
    if c.kind == "target" and i == 1:
        return True                            # the parked robot must arrive later: always longer
    levels = _mdd(node, agent_id, by_id, dists)
    t = c.time
    if c.kind in ("vertex", "target"):
        return forced_at(levels, c.cell, t)
    path = node.paths[agent_id]
    return forced_at(levels, at(path, t), t) and forced_at(levels, at(path, t + 1), t + 1)


def _branches(conflict: Conflict, node: _Node):
    t = conflict.time
    get = node.constraints.get
    if conflict.kind == "vertex":
        for a in conflict.agents:
            c = get(a, NO_CONSTRAINTS)
            yield a, replace(c, vertex=c.vertex | {(conflict.cell, t)})
    elif conflict.kind == "target":
        mover, parked = conflict.agents
        c = get(parked, NO_CONSTRAINTS)
        yield parked, replace(c, min_arrival=max(c.min_arrival, t + 1))
        c = get(mover, NO_CONSTRAINTS)
        yield mover, replace(c, avoid_from=c.avoid_from + ((conflict.cell, t),))
    else:
        for a in conflict.agents:
            c = get(a, NO_CONSTRAINTS)
            move = (at(node.paths[a], t), at(node.paths[a], t + 1), t)
            yield a, replace(c, edge=c.edge | {move})


def _precheck(grid: Grid, agents: Sequence[Agent], dists: Optional[Dict[str, Dict[Cell, int]]] = None):
    """Cheap checks that make the search pointless; returns (status, message) or None.

    The reachability check computes each goal's distance table; pass `dists` to keep
    them (by robot id) so the search doesn't compute them again."""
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
        d = distances_to(grid, a.goal)
        if dists is not None:
            dists[a.id] = d
        if a.start not in d:
            return "unreachable", f"{a.id}'s goal {a.goal} can't be reached from {a.start}"
    return None
