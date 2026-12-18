"""Grid model and helpers."""
from __future__ import annotations
from collections import deque
from typing import Callable, List
from .types import Cell


def cell_key(c: Cell) -> str:
    return f"{c.x},{c.y}"


def st_key(c: Cell, t: int) -> str:
    return f"{c.x},{c.y}@{t}"


def eq_cell(a: Cell, b: Cell) -> bool:
    return a.x == b.x and a.y == b.y


class Grid:
    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self.obstacles: set[str] = set()


def mulberry32(seed: int) -> Callable[[], float]:
    """Deterministic uniform RNG matching the original TS implementation."""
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
    g = Grid(rows, cols)
    rng = mulberry32(seed)
    target = int(rows * cols * obstacle_density)
    attempts = 0
    while len(g.obstacles) < target and attempts < max(target, 1) * 10:
        x = int(rng() * cols)
        y = int(rng() * rows)
        g.obstacles.add(cell_key(Cell(x, y)))
        attempts += 1
    connect_regions(g)
    return g


def free_regions(grid: Grid) -> List[set]:
    """Connected groups of open cells (4-neighbour), largest first, as sets of (x, y)."""
    seen: set = set()
    regions: List[set] = []
    for y in range(grid.rows):
        for x in range(grid.cols):
            if (x, y) in seen or not is_free(grid, Cell(x, y)):
                continue
            region = {(x, y)}
            queue = deque([(x, y)])
            seen.add((x, y))
            while queue:
                cx, cy = queue.popleft()
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if (nx, ny) not in seen and is_free(grid, Cell(nx, ny)):
                        seen.add((nx, ny))
                        region.add((nx, ny))
                        queue.append((nx, ny))
            regions.append(region)
    regions.sort(key=len, reverse=True)
    return regions


def reachable_from(grid: Grid, start: Cell) -> set:
    """All open cells reachable from start, as (x, y) tuples."""
    for region in free_regions(grid):
        if (start.x, start.y) in region:
            return region
    return set()


def connect_regions(grid: Grid) -> None:
    """Remove the fewest obstacles needed so every open cell can reach every other.

    For each sealed-off region, a 0-1 BFS finds the route to the main region that
    crosses the fewest obstacles, and those obstacles are removed.
    """
    regions = free_regions(grid)
    while len(regions) > 1:
        main, pocket = regions[0], regions[-1]
        dist = {c: 0 for c in pocket}
        parent: dict = {c: None for c in pocket}
        queue = deque(pocket)
        end = None
        while queue:
            cx, cy = queue.popleft()
            if (cx, cy) in main:
                end = (cx, cy)
                break
            for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if not (0 <= nx < grid.cols and 0 <= ny < grid.rows):
                    continue
                step = 1 if f"{nx},{ny}" in grid.obstacles else 0
                nd = dist[(cx, cy)] + step
                if nd < dist.get((nx, ny), 1 << 30):
                    dist[(nx, ny)] = nd
                    parent[(nx, ny)] = (cx, cy)
                    (queue.appendleft if step == 0 else queue.append)((nx, ny))
        while end is not None:
            grid.obstacles.discard(f"{end[0]},{end[1]}")
            end = parent[end]
        regions = free_regions(grid)


def is_free(grid: Grid, c: Cell) -> bool:
    if c.x < 0 or c.y < 0 or c.x >= grid.cols or c.y >= grid.rows:
        return False
    return cell_key(c) not in grid.obstacles


def neighbors(grid: Grid, c: Cell) -> List[Cell]:
    cands = [
        Cell(c.x + 1, c.y),
        Cell(c.x - 1, c.y),
        Cell(c.x, c.y + 1),
        Cell(c.x, c.y - 1),
        Cell(c.x, c.y),  # wait
    ]
    return [n for n in cands if is_free(grid, n)]


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a.x - b.x) + abs(a.y - b.y)
