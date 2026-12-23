"""A scripted person who walks back and forth across the floor.

It stands in for a moving obstacle until the camera exists (M3). The person walks
around walls (never through them), waits if a robot is in the next cell, and
takes one cell every `step_ticks` engine ticks. While stepping it occupies both
cells, like a robot does.
"""
from __future__ import annotations

from collections import deque
from typing import Callable, List, Optional, Set, Tuple

Cell = Tuple[int, int]


def _route(rows: int, cols: int, walls: Set[Cell], start: Cell, goal: Cell) -> Optional[List[Cell]]:
    """Shortest route around walls (breadth-first), or None."""
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            out = []
            while c is not None:
                out.append(c)
                c = prev[c]
            return out[::-1]
        x, y = c
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= n[0] < cols and 0 <= n[1] < rows and n not in walls and n not in prev:
                prev[n] = c
                q.append(n)
    return None


class ScriptedPerson:
    def __init__(self, rows: int, cols: int, ends: Tuple[Cell, Cell], step_ticks: int = 4):
        self.rows, self.cols = rows, cols
        self.ends = ends
        self.step_ticks = step_ticks
        self.cell: Cell = ends[0]
        self.next: Optional[Cell] = None
        self.left = 0                      # ticks until the current step lands
        self.target = 1                    # index into ends
        self.route: List[Cell] = []
        self.waited = 0                    # ticks spent waiting for a robot to clear the next cell

    def cells(self) -> Set[Cell]:
        return {self.cell} | ({self.next} if self.next else set())

    def fraction(self, phase: float) -> float:
        """How far into the current step the person is, 0..1, for drawing."""
        if not self.next:
            return 0.0
        return min(1.0, (self.step_ticks - self.left + phase) / self.step_ticks)

    def tick(self, walls: Set[Cell], busy: Callable[[Cell], bool], robots: Set[Cell] = frozenset()) -> None:
        """Advance one engine tick.

        `busy(cell)` says whether a robot is in or entering the cell; `robots` are the
        cells robots stand on. The person walks around robots when there's a way
        round, and otherwise waits for them.
        """
        if self.next:
            self.left -= 1
            if self.left <= 0:
                self.cell, self.next = self.next, None
            return
        goal = self.ends[self.target]
        near = abs(self.cell[0] - goal[0]) + abs(self.cell[1] - goal[1]) <= 1
        if self.cell == goal or (near and goal in robots):      # a robot parked on the end: turn back here
            self.target = 1 - self.target
            goal = self.ends[self.target]
            self.route = []                 # the old route ends here: plan the way back
        if (not self.route or self.route[0] != self.cell or any(c in walls for c in self.route)
                or any(busy(c) for c in self.route[1:3])):
            around = _route(self.rows, self.cols, walls | (set(robots) - {goal}), self.cell, goal)
            self.route = around or _route(self.rows, self.cols, walls, self.cell, goal) or [self.cell]
        if len(self.route) < 2:
            return
        nxt = self.route[1]
        if busy(nxt):
            self.waited += 1
            return                         # a robot is there and there's no way round: wait
        self.route = self.route[1:]
        self.next, self.left = nxt, self.step_ticks
