"""Action Dependency Graph (ADG) for executing a plan with real timing.

A synchronous plan says where every robot is at every time step. Real robots
run early or late, so the executor drops the clock and keeps only the order
that matters (Hönig et al., "Persistent and Robust Execution of MAPF Schedules
in Warehouses", RA-L 2019):

- each robot does its own moves in order (type-1 edges), and
- a robot may move into cell c only after every robot that leaves c earlier in
  the plan, or at the same step, has finished leaving it (type-2 edges).

Waits in the plan are not actions; they are dropped. A plan without rotation
cycles gives an acyclic graph, so executing it this way can't deadlock and
can't make two robots meet, whatever their speeds.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

Cell = Tuple[int, int]
Deps = Dict[Tuple[str, int], Dict[str, int]]


def at(path: List[Cell], t: int) -> Cell:
    return path[t] if t < len(path) else path[-1]


def next_move(path: List[Cell], k: int) -> Optional[int]:
    """The first step >= k at which the robot moves, or None if it never moves again."""
    for t in range(k, len(path) - 1):
        if path[t + 1] != path[t]:
            return t
    return None


def build_dependencies(paths: Dict[str, List[Cell]]) -> Deps:
    """For each move (robot, step k), the progress each other robot must have reached.

    `deps[(i, k)][j] = n` means robot i's move at step k may start only once
    robot j has completed its moves up to step n - 1 (its progress is >= n).
    """
    leaves: Dict[Cell, List[Tuple[int, str]]] = defaultdict(list)
    for j, p in paths.items():
        for m in range(len(p) - 1):
            if p[m + 1] != p[m]:
                leaves[p[m]].append((m, j))
    deps: Deps = {}
    for i, p in paths.items():
        for k in range(len(p) - 1):
            if p[k + 1] == p[k]:
                continue
            need: Dict[str, int] = {}
            for m, j in leaves.get(p[k + 1], ()):
                if j != i and m <= k:
                    need[j] = max(need.get(j, 0), m + 1)
            deps[(i, k)] = need
    return deps
