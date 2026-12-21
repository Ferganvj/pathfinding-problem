"""Occupancy grid, map generation and distance maps.

Cells are (x, y) tuples. The map generator is ported from v2 and uses the same
random number generator, so a given seed gives the same map in v2 and v3.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Set, Tuple

Cell = Tuple[int, int]

STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class Grid:
    rows: int
    cols: int
    blocked: Set[Cell] = field(default_factory=set)

    def in_bounds(self, c: Cell) -> bool:
        return 0 <= c[0] < self.cols and 0 <= c[1] < self.rows

    def is_free(self, c: Cell) -> bool:
        return self.in_bounds(c) and c not in self.blocked

    def free_cells(self) -> List[Cell]:
        return [(x, y) for y in range(self.rows) for x in range(self.cols) if (x, y) not in self.blocked]


def distances_to(grid: Grid, goal: Cell) -> Dict[Cell, int]:
    """Shortest step count from every free cell that can reach `goal` (backward BFS).

    Used as the A* heuristic. Cells missing from the result can't reach the goal.
    """
    if not grid.is_free(goal):
        return {}
    cols, rows, blocked = grid.cols, grid.rows, grid.blocked      # inlined: this runs once per robot per plan
    dist = {goal: 0}
    queue = deque([goal])
    pop, push = queue.popleft, queue.append
    while queue:
        c = pop()
        x, y = c
        d = dist[c] + 1
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):    # same order as STEPS
            if n not in dist and 0 <= n[0] < cols and 0 <= n[1] < rows and n not in blocked:
                dist[n] = d
                push(n)
    return dist


def free_regions(grid: Grid) -> List[Set[Cell]]:
    """Connected groups of free cells (4-neighbour), largest first."""
    seen: Set[Cell] = set()
    regions: List[Set[Cell]] = []
    for c in grid.free_cells():
        if c in seen:
            continue
        region = set(distances_to(grid, c))
        seen |= region
        regions.append(region)
    regions.sort(key=len, reverse=True)
    return regions


def mulberry32(seed: int) -> Callable[[], float]:
    """Deterministic uniform RNG, identical to v2's."""
    state = [seed & 0xFFFFFFFF]

    def rng() -> float:
        state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = state[0]
        t = (((t ^ (t >> 15)) & 0xFFFFFFFF) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) & 0xFFFFFFFF) * (t | 61))) & 0xFFFFFFFF
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return rng


def make_grid(rows: int, cols: int, obstacle_density: float, seed: int = 1) -> Grid:
    """Random obstacles, then sealed-off pockets are joined to the rest (as in v2)."""
    g = Grid(rows, cols)
    rng = mulberry32(seed)
    target = int(rows * cols * obstacle_density)
    attempts = 0
    while len(g.blocked) < target and attempts < max(target, 1) * 10:
        g.blocked.add((int(rng() * cols), int(rng() * rows)))
        attempts += 1
    connect_regions(g)
    return g


def connect_regions(grid: Grid) -> None:
    """Remove the fewest obstacles needed so every free cell can reach every other.

    For each sealed-off region, a 0-1 BFS finds the route to the main region that
    crosses the fewest obstacles, and those obstacles are removed.
    """
    regions = free_regions(grid)
    while len(regions) > 1:
        main, pocket = regions[0], regions[-1]
        dist = {c: 0 for c in pocket}
        parent: Dict[Cell, Cell | None] = {c: None for c in pocket}
        queue = deque(pocket)
        end = None
        while queue:
            cx, cy = queue.popleft()
            if (cx, cy) in main:
                end = (cx, cy)
                break
            for dx, dy in STEPS:
                n = (cx + dx, cy + dy)
                if not grid.in_bounds(n):
                    continue
                step = 1 if n in grid.blocked else 0
                nd = dist[(cx, cy)] + step
                if nd < dist.get(n, 1 << 30):
                    dist[n] = nd
                    parent[n] = (cx, cy)
                    (queue.appendleft if step == 0 else queue.append)(n)
        while end is not None:
            grid.blocked.discard(end)
            end = parent[end]
        regions = free_regions(grid)
