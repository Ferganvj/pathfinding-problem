"""Plan and step checks used by the engine at runtime.

Deliberately written without any planner code, so a planner bug can't hide
itself: every plan is checked here before robots follow it, and every executed
step is checked again afterwards.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Set, Tuple

Cell = Tuple[int, int]


def _free(c: Cell, rows: int, cols: int, blocked: Set[Cell]) -> bool:
    return 0 <= c[0] < cols and 0 <= c[1] < rows and c not in blocked


def _loops(before: Dict[str, Cell], after: Dict[str, Cell]) -> List[Tuple[str, ...]]:
    """Groups of robots that each move into the cell the next one leaves, closing a loop (swaps included)."""
    at = {c: r for r, c in before.items()}
    nxt = {}
    for r in before:
        if after[r] != before[r]:
            other = at.get(after[r])
            if other is not None and after[other] != before[other]:
                nxt[r] = other
    found, done = [], set()
    for r in nxt:
        walk = []
        cur = r
        while cur in nxt and cur not in done and cur not in walk:
            walk.append(cur)
            cur = nxt[cur]
        if cur in walk:
            found.append(tuple(walk[walk.index(cur):]))
        done.update(walk)
    return found


def step_problems(before: Dict[str, Cell], after: Dict[str, Cell], rows: int, cols: int,
                  blocked: Set[Cell]) -> List[str]:
    """What's wrong with moving every robot from `before` to `after` in one step."""
    out = []
    for r in before:
        a, b = before[r], after[r]
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1:
            out.append(f"{r} jumps from {a} to {b}")
        if not _free(b, rows, cols, blocked):
            out.append(f"{r} enters blocked cell {b}")
    cells: Dict[Cell, str] = {}
    for r, c in after.items():
        if c in cells:
            out.append(f"{cells[c]} and {r} both in {c}")
        cells[c] = r
    for loop in _loops(before, after):
        out.append(("swap" if len(loop) == 2 else "rotation") + " of " + ", ".join(loop))
    return out


def plan_problems(paths: Dict[str, List[Cell]], positions: Dict[str, Cell], goals: Dict[str, Cell],
                  rows: int, cols: int, blocked: Set[Cell]) -> List[str]:
    """What's wrong with a plan, given where robots are now and the current map and goals."""
    out = []
    if set(paths) != set(positions):
        return [f"plan covers {sorted(paths)}, robots are {sorted(positions)}"]
    for r, p in paths.items():
        if not p:
            out.append(f"{r} has an empty path")
            continue
        if p[0] != positions[r]:
            out.append(f"{r}'s path starts at {p[0]}, robot is at {positions[r]}")
        if p[-1] != goals[r]:
            out.append(f"{r}'s path ends at {p[-1]}, goal is {goals[r]}")
    starts = [p[0] for p in paths.values()]
    if len(set(starts)) != len(starts):
        out.append("two robots start in the same cell")
    out += [f"{r} starts in blocked cell {p[0]}" for r, p in paths.items() if not _free(p[0], rows, cols, blocked)]
    if out:
        return out
    horizon = max(len(p) for p in paths.values())
    at = lambda r, t: paths[r][min(t, len(paths[r]) - 1)]
    for t in range(horizon):
        before = {r: at(r, t) for r in paths}
        after = {r: at(r, t + 1) for r in paths}
        for problem in step_problems(before, after, rows, cols, blocked):
            out.append(f"t={t}: {problem}")
        if out:
            break
    return out
