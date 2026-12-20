"""Multi-valued decision diagrams (MDDs) for classifying CBS conflicts.

An MDD for one robot lists, for each time step, every cell the robot can be in
on some shortest path that respects its constraints. If a level holds a single
cell, every shortest path passes through it, so forbidding it makes the robot's
path longer (Boyarski et al. 2015, "ICBS").
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Set

from .astar import AvoidFrom, EdgeConstraints, VertexConstraints
from .grid import Cell


def build_mdd(
    start: Cell,
    goal: Cell,
    length: int,
    dist: Mapping[Cell, int],
    vertex: VertexConstraints,
    edge: EdgeConstraints,
    avoid_from: AvoidFrom,
) -> List[Set[Cell]]:
    """Levels 0..length; the last move onto the goal must be a real move, as in A*."""

    def allowed(c: Cell, t: int) -> bool:
        return (c, t) not in vertex and not (c in avoid_from and t >= avoid_from[c])

    def steps(c: Cell):
        x, y = c
        return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1), c)

    def move_ok(c: Cell, n: Cell, t: int) -> bool:
        if (c, n, t) in edge:
            return False
        return not (t + 1 == length and n == c == goal)

    forward: List[Set[Cell]] = [{start}]
    for t in range(length):
        level: Set[Cell] = set()
        for c in forward[t]:
            for n in steps(c):
                d = dist.get(n)
                if d is None or t + 1 + d > length or not allowed(n, t + 1) or not move_ok(c, n, t):
                    continue
                level.add(n)
        forward.append(level)

    levels: List[Set[Cell]] = [set() for _ in range(length + 1)]
    levels[length] = forward[length] & {goal}
    for t in range(length - 1, -1, -1):
        nxt = levels[t + 1]
        levels[t] = {c for c in forward[t] if any(n in nxt and move_ok(c, n, t) for n in steps(c))}
    return levels


def forced_at(levels: List[Set[Cell]], cell: Cell, t: int) -> bool:
    """True if every shortest path is in `cell` at time t."""
    if t >= len(levels):
        return False
    return levels[t] == {cell}


MDDCache = Dict[str, List[Set[Cell]]]
