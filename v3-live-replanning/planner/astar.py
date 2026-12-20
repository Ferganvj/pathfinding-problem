"""Space-time A* for one robot, with constraints and a deadline.

States are (cell, t). Every action, waiting included, costs 1, so g == t.
After the robot's last constraint, time no longer matters, so later states with
the same cell are treated as one. That keeps the search finite without a
horizon: if no path exists, the search ends and says so.

A robot's arrival time is when it last moves onto its goal; it stays there
afterwards. So a goal reached by waiting on it doesn't count as a new arrival
(this is what makes a minimum arrival time, used by target reasoning, exact).
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import AbstractSet, Dict, List, Mapping, Optional, Tuple

from .grid import Cell

VertexConstraints = AbstractSet[Tuple[Cell, int]]          # robot may not be in cell at t
EdgeConstraints = AbstractSet[Tuple[Cell, Cell, int]]      # robot may not move a -> b between t and t+1
AvoidFrom = Mapping[Cell, int]                             # robot may not be in cell at any time >= t

# Checking the clock costs time, so it is checked once every this many expansions.
CLOCK_EVERY = 256


@dataclass
class AStarResult:
    path: Optional[List[Cell]]
    status: str            # "found" | "no_path" | "timeout"
    expansions: int


def constraint_horizon(vertex: VertexConstraints, edge: EdgeConstraints, avoid_from: AvoidFrom, min_arrival: int) -> int:
    """First time step after which no constraint depends on time."""
    last_t = max([t for _, t in vertex] + [t for _, _, t in edge] + list(avoid_from.values()) + [min_arrival - 1],
                 default=-1)
    return last_t + 1


def goal_release(goal: Cell, vertex: VertexConstraints, min_arrival: int) -> int:
    """Earliest allowed arrival on the goal."""
    return max(min_arrival, 1 + max((t for c, t in vertex if c == goal), default=-1))


def space_time_astar(
    start: Cell,
    goal: Cell,
    dist: Dict[Cell, int],
    vertex: VertexConstraints = frozenset(),
    edge: EdgeConstraints = frozenset(),
    deadline: Optional[float] = None,
    avoid_from: AvoidFrom = {},
    min_arrival: int = 0,
) -> AStarResult:
    """Shortest path from start to goal that respects the constraints.

    `dist` is the true distance to `goal` from every cell that can reach it
    (see grid.distances_to). It is the heuristic, and it also defines which cells
    are free. `deadline` is a time.monotonic() value.
    """
    if start not in dist or start in avoid_from and avoid_from[start] <= 0 or (start, 0) in vertex:
        return AStarResult(None, "no_path", 0)
    if deadline is not None and time.monotonic() > deadline:
        return AStarResult(None, "timeout", 0)

    t_cap = constraint_horizon(vertex, edge, avoid_from, min_arrival)
    release = goal_release(goal, vertex, min_arrival)

    # node: (cell, parent index, arrived-by-waiting-on-goal)
    nodes: List[Tuple[Cell, int, bool]] = [(start, -1, False)]
    h0 = dist[start]
    heap: List[Tuple[int, int, int, int]] = [(h0, h0, 0, 0)]  # (f, h, t, node index)
    closed = set()
    expansions = 0

    while heap:
        _f, _h, t, idx = heapq.heappop(heap)
        cell, _parent, waited = nodes[idx]
        key = (cell, t if t < t_cap else t_cap, waited)
        if key in closed:
            continue
        closed.add(key)

        if cell == goal and not waited and t >= release:
            path = []
            while idx != -1:
                path.append(nodes[idx][0])
                idx = nodes[idx][1]
            path.reverse()
            return AStarResult(path, "found", expansions)

        expansions += 1
        if deadline is not None and expansions % CLOCK_EVERY == 0 and time.monotonic() > deadline:
            return AStarResult(None, "timeout", expansions)

        nt = t + 1
        nt_key = nt if nt < t_cap else t_cap
        x, y = cell
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1), cell):
            nh = dist.get(nxt)
            if nh is None:
                continue                      # blocked, outside, or can't reach the goal
            if (nxt, nt) in vertex or (cell, nxt, t) in edge:
                continue
            if nxt in avoid_from and nt >= avoid_from[nxt]:
                continue
            nwaited = nxt == cell == goal
            if (nxt, nt_key, nwaited) in closed:
                continue
            nodes.append((nxt, idx, nwaited))
            heapq.heappush(heap, (nt + nh, nh, nt, len(nodes) - 1))

    return AStarResult(None, "no_path", expansions)
