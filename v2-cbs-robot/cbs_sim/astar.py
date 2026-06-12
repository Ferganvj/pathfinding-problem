"""Low-level A* with vertex/edge constraints and congestion-aware cost."""
from __future__ import annotations
import heapq
from typing import List, Optional, Tuple
from .types import Cell, Constraint, Path
from .grid import Grid, neighbors, manhattan, eq_cell, st_key, cell_key
from .congestion import CongestionField, congestion_at


class AStarResult:
    def __init__(self, path: Optional[Path], expansions: int, cost: float):
        self.path = path
        self.expansions = expansions
        self.cost = cost


def _build_constraint_index(constraints: List[Constraint], agent_id: str) -> Tuple[set, set]:
    vertex: set = set()
    edge: set = set()
    for c in constraints:
        if c.agent_id != agent_id:
            continue
        if c.kind == "vertex":
            vertex.add(st_key(c.cell, c.time))
        else:
            edge.add(f"{cell_key(c.from_cell)}->{cell_key(c.to_cell)}@{c.time}")
    return vertex, edge


def a_star_low_level(
    grid: Grid,
    start: Cell,
    goal: Cell,
    constraints: List[Constraint],
    agent_id: str,
    congestion: Optional[CongestionField],
    congestion_weight: float,
    max_t: int = 200,
) -> AStarResult:
    vertex, edge = _build_constraint_index(constraints, agent_id)

    # Goal must be held past the latest vertex constraint that targets it.
    goal_release_time = 0
    for c in constraints:
        if c.agent_id != agent_id:
            continue
        if c.kind == "vertex" and eq_cell(c.cell, goal):
            goal_release_time = max(goal_release_time, c.time + 1)

    # Nodes stored in a flat list for cheap parent reconstruction.
    nodes: List[Tuple[Cell, int, int]] = []  # (cell, t, parent_idx)
    counter = 0
    open_heap: List[Tuple[float, int, float, int]] = []  # (f, tiebreak, g, idx)

    nodes.append((start, 0, -1))
    heapq.heappush(open_heap, (manhattan(start, goal), counter, 0.0, 0))

    closed: dict[str, float] = {}
    expansions = 0

    while open_heap:
        _f, _, g, idx = heapq.heappop(open_heap)
        cell, t, _parent = nodes[idx]
        expansions += 1

        if eq_cell(cell, goal) and t >= goal_release_time:
            path: Path = []
            cur = idx
            while cur != -1:
                c, _, p = nodes[cur]
                path.append(c)
                cur = p
            path.reverse()
            return AStarResult(path, expansions, g)

        if t >= max_t:
            continue

        k = st_key(cell, t)
        prev = closed.get(k)
        if prev is not None and prev <= g:
            continue
        closed[k] = g

        for nxt in neighbors(grid, cell):
            next_t = t + 1
            if st_key(nxt, next_t) in vertex:
                continue
            if f"{cell_key(cell)}->{cell_key(nxt)}@{t}" in edge:
                continue
            step_cost = 1.0
            cong_cost = (
                congestion_at(congestion, nxt, next_t) * congestion_weight
                if congestion
                else 0.0
            )
            ng = g + step_cost + cong_cost
            nh = manhattan(nxt, goal)
            counter += 1
            child_idx = len(nodes)
            nodes.append((nxt, next_t, idx))
            heapq.heappush(open_heap, (ng + nh, counter, ng, child_idx))

    return AStarResult(None, expansions, float("inf"))
