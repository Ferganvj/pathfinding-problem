"""Space-time A* for one robot, with constraints and a deadline.

States are (cell, t). Every action, waiting included, costs 1, so g == t.
After the robot's last constraint, time no longer matters, so later states with
the same cell are treated as one. That keeps the search finite without a
horizon: if no path exists, the search ends and says so.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import AbstractSet, Dict, List, Optional, Tuple

from .grid import Cell

VertexConstraints = AbstractSet[Tuple[Cell, int]]          # robot may not be in cell at t
EdgeConstraints = AbstractSet[Tuple[Cell, Cell, int]]      # robot may not move a -> b between t and t+1

# Checking the clock costs time, so it is checked once every this many expansions.
CLOCK_EVERY = 256


@dataclass
class AStarResult:
    path: Optional[List[Cell]]
    status: str            # "found" | "no_path" | "timeout"
    expansions: int


def space_time_astar(
    start: Cell,
    goal: Cell,
    dist: Dict[Cell, int],
    vertex: VertexConstraints = frozenset(),
    edge: EdgeConstraints = frozenset(),
    deadline: Optional[float] = None,
) -> AStarResult:
    """Shortest path from start to goal that respects the constraints.

    `dist` is the true distance to `goal` from every cell that can reach it
    (see grid.distances_to). It is the heuristic, and it also defines which cells
    are free. `deadline` is a time.monotonic() value.
    """
    if start not in dist:
        return AStarResult(None, "no_path", 0)
    if deadline is not None and time.monotonic() > deadline:
        return AStarResult(None, "timeout", 0)

    last_t = max([t for _, t in vertex] + [t for _, _, t in edge], default=-1)
    t_cap = last_t + 1          # states at t >= t_cap are time-independent
    # The robot must not finish on its goal before the last time it is barred from it.
    release = 1 + max((t for c, t in vertex if c == goal), default=-1)

    nodes: List[Tuple[Cell, int]] = [(start, -1)]       # (cell, parent index)
    h0 = dist[start]
    heap: List[Tuple[int, int, int, int]] = [(h0, h0, 0, 0)]  # (f, h, t, node index)
    closed = set()
    expansions = 0

    while heap:
        _f, _h, t, idx = heapq.heappop(heap)
        cell = nodes[idx][0]
        key = (cell, t if t < t_cap else t_cap)
        if key in closed:
            continue
        closed.add(key)

        if cell == goal and t >= release:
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
        x, y = cell
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1), cell):
            nh = dist.get(nxt)
            if nh is None:
                continue                      # blocked, outside, or can't reach the goal
            if (nxt, nt) in vertex or (cell, nxt, t) in edge:
                continue
            if (nxt, nt if nt < t_cap else t_cap) in closed:
                continue
            nodes.append((nxt, idx))
            heapq.heappush(heap, (nt + nh, nh, nt, len(nodes) - 1))

    return AStarResult(None, "no_path", expansions)
