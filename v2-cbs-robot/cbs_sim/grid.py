"""Grid model and helpers."""
from __future__ import annotations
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
    return g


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
