"""LaCAM: a fast, complete search for multi-robot paths, with PIBT generating moves.

Written for v3 from the papers:
- LaCAM: Okumura, "LaCAM: Search-Based Algorithm for Quick Multi-Agent
  Pathfinding", AAAI 2023.
- PIBT: Okumura, Machida, Défago, Tamura, "Priority Inheritance with
  Backtracking for Iterative Multi-agent Path Finding", AIJ 2022.

How it works, briefly. The search moves through *configurations* (one cell per
robot). From each configuration, PIBT proposes one next step for all robots at
once, in a few microseconds per robot. If that leads nowhere, LaCAM lazily adds
constraints ("robot i must go to cell v next") and asks PIBT again, so over time
every possible next step can be tried. That makes the search complete: given
enough time it finds a solution if one exists, and if it runs out of
configurations it has proved there is none. Solutions are valid but not
shortest; CBS is used when an optimal plan is needed and time allows.

v3 additions:
- No swaps and no rotations: a move that would close a loop of robots, each
  entering the cell the next one is leaving, is never generated, so plans are
  safe for the dependency-graph executor (see cbs.py).
- Moving obstacles (M5b): a robot's `avoid` set lists (cell, t) pairs it must stay
  out of. While any are left, a configuration at another time is another state;
  after the last one, time no longer matters. Without them nothing changes.
- Resumable: `run(deadline)` can stop at a deadline and continue later from
  where it left off, as long as the map and robots haven't changed.
"""
from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from .cbs import Agent, PlanResult, _precheck, arrival_time
from .grid import Cell, Grid

Config = Tuple[Cell, ...]


@dataclass
class _Low:
    """A node of the lazy constraint tree: robot `who` must move to `where` next."""
    parent: Optional["_Low"]
    who: int
    where: Optional[Cell]
    depth: int

    def constraints(self):
        node = self
        while node is not None and node.who >= 0:
            yield node.who, node.where
            node = node.parent


@dataclass
class _High:
    config: Config
    parent: Optional["_High"]
    order: List[int]
    priorities: List[float]
    t: int = 0                      # steps from the start, capped once no `avoid` entry is left
    tree: Deque[_Low] = field(default_factory=deque)


class LaCAM:
    """Resumable LaCAM search for one fixed map and set of robots."""

    def __init__(self, grid: Grid, agents: Sequence[Agent], seed: int = 0):
        self.grid = grid
        self.agents = list(agents)
        self.ids = [a.id for a in agents]
        self.result = PlanResult(status="timeout", planner="LaCAM")
        self._t_used = 0.0
        dists: Dict[str, Dict[Cell, int]] = {}
        problem = _precheck(grid, agents, dists)
        if problem:
            self.result.status, self.result.message = problem
            self.open: List[_High] = []
            return
        self.goals: Config = tuple(a.goal for a in agents)
        self.dists = [dists[a.id] for a in agents]
        self.rng = random.Random(seed)
        self.avoid = [a.avoid for a in agents]
        self.t_cap = 1 + max((t for s in self.avoid for _, t in s), default=-1)
        # from this step on, every robot may stay on its goal for good
        self.t_goals = 1 + max((t for a in agents for c, t in a.avoid if c == a.goal), default=-1)
        start: Config = tuple(a.start for a in agents)
        root = self._node(start, None)
        self.open = [root]
        self.explored: Dict[Tuple[Config, int], _High] = {(start, 0): root}
        self.result.nodes_generated = 1

    # --- public -----------------------------------------------------------------

    @property
    def done(self) -> bool:
        return self.result.status != "timeout"

    def run(self, deadline: float, max_expansions: Optional[int] = None) -> PlanResult:
        """Search until solved, proved unsolvable, or `deadline` (time.monotonic()) passes.

        `max_expansions` also stops it after that many expansions in this call, which
        makes results independent of machine speed (used in tests).
        """
        if self.done:
            return self.result
        t0 = time.monotonic()
        n = len(self.ids)
        stop_at = None if max_expansions is None else self.result.nodes_expanded + max_expansions
        try:
            while self.open:
                if time.monotonic() > deadline or stop_at is not None and self.result.nodes_expanded >= stop_at:
                    return self.result
                node = self.open[-1]
                if node.config == self.goals and node.t >= self.t_goals:
                    self._finish(node)
                    return self.result
                if not node.tree:
                    self.open.pop()
                    continue
                low = node.tree.popleft()
                self.result.nodes_expanded += 1
                if low.depth < n:
                    i = node.order[low.depth]
                    moves = self._moves(node.config[i])
                    self.rng.shuffle(moves)
                    for v in moves:
                        node.tree.append(_Low(low, i, v, low.depth + 1))
                new = self._generate(node, low)
                if new is None:
                    continue
                key = (new, min(node.t + 1, self.t_cap))
                seen = self.explored.get(key)
                if seen is not None:
                    self.open.append(seen)
                    continue
                child = self._node(new, node)
                self.explored[key] = child
                self.open.append(child)
                self.result.nodes_generated += 1
            self.result.status = "no_solution"
            self.result.message = "every reachable configuration was explored"
            return self.result
        finally:
            self._t_used += time.monotonic() - t0
            self.result.elapsed_ms = self._t_used * 1000

    # --- internals --------------------------------------------------------------

    def _node(self, config: Config, parent: Optional[_High]) -> _High:
        # PIBT's priorities: start from distance to goal (scaled below 1); every step a
        # robot is not on its goal, its priority grows by 1, so a robot that keeps
        # getting pushed aside eventually goes first. On its goal it drops back to
        # the fractional part.
        n = len(config)
        if parent is None:
            prio = [self.dists[i][config[i]] / (n * 1000.0) for i in range(n)]
        else:
            prio = [parent.priorities[i] + 1 if config[i] != self.goals[i]
                    else parent.priorities[i] - int(parent.priorities[i]) for i in range(n)]
        order = sorted(range(n), key=lambda i: (-prio[i], i))
        node = _High(config, parent, order, prio, 0 if parent is None else min(parent.t + 1, self.t_cap))
        node.tree.append(_Low(None, -1, None, 0))
        return node

    def _moves(self, c: Cell) -> List[Cell]:
        x, y = c
        return [n for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1), c) if self.grid.is_free(n)]

    def _generate(self, node: _High, low: _Low) -> Optional[Config]:
        """One step for all robots: the low-level constraints first, then PIBT for the rest."""
        q_from = node.config
        n = len(q_from)
        q_to: List[Optional[Cell]] = [None] * n
        occ_now = {c: i for i, c in enumerate(q_from)}
        occ_next: Dict[Cell, int] = {}
        for i, v in low.constraints():
            if v in occ_next:
                return None
            q_to[i] = v
            occ_next[v] = i
        t = node.t + 1 if node.t < self.t_cap else None              # None: no `avoid` entry applies any more
        for i in node.order:
            if q_to[i] is None:
                self._pibt(i, q_from, q_to, occ_now, occ_next, t)
        if not _valid_step(q_from, q_to, self._moves):
            return None
        if t is not None and any((c, t) in self.avoid[i] for i, c in enumerate(q_to)):
            return None
        return tuple(q_to)

    def _pibt(self, i, q_from, q_to, occ_now, occ_next, t=None) -> bool:
        dist = self.dists[i]
        cands = self._moves(q_from[i])
        self.rng.shuffle(cands)
        cands.sort(key=lambda u: dist.get(u, 1 << 30))
        for v in cands:
            if v in occ_next:
                continue
            if t is not None and (v, t) in self.avoid[i]:
                continue
            if _closes_cycle(i, v, q_from, q_to, occ_now):
                continue
            q_to[i] = v
            occ_next[v] = i
            j = occ_now.get(v)
            if j is not None and j != i and q_to[j] is None:
                if not self._pibt(j, q_from, q_to, occ_now, occ_next, t):
                    continue
            return True
        q_to[i] = q_from[i]
        occ_next[q_from[i]] = i
        return False

    def _finish(self, goal_node: _High) -> None:
        configs = []
        node = goal_node
        while node is not None:
            configs.append(node.config)
            node = node.parent
        configs.reverse()
        paths = {}
        for k, a in enumerate(self.ids):
            p = [q[k] for q in configs]
            while len(p) > 1 and p[-1] == p[-2]:
                p.pop()
            paths[a] = p
        self.result.status = "solved"
        self.result.paths = paths
        self.result.cost = sum(arrival_time(p) for p in paths.values())


def _closes_cycle(i, v, q_from, q_to, occ_now) -> bool:
    """Would robot i moving into v close a loop of robots each entering the next one's cell?"""
    j = occ_now.get(v)
    if j is None or j == i:
        return False
    cur, seen = j, set()
    while True:
        target = q_to[cur]
        if target is None or target == q_from[cur]:
            return False
        k = occ_now.get(target)
        if k is None:
            return False
        if k == i:
            return True
        if k in seen:
            return False
        seen.add(k)
        cur = k


def _valid_step(q_from, q_to, moves) -> bool:
    """Every robot moves to a neighbouring free cell or waits; no shared cells; no swaps or rotations."""
    if any(v is None for v in q_to) or len(set(q_to)) != len(q_to):
        return False
    for a, b in zip(q_from, q_to):
        if b not in moves(a):
            return False
    occ_now = {c: i for i, c in enumerate(q_from)}
    succ = {}
    for i, (a, b) in enumerate(zip(q_from, q_to)):
        if a != b and b in occ_now and q_to[occ_now[b]] != b:
            succ[i] = occ_now[b]
    done = set()
    for start in succ:
        path, cur = set(), start
        while cur in succ and cur not in done:
            if cur in path:
                return False
            path.add(cur)
            cur = succ[cur]
        done |= path
    return True


def solve_lacam(grid: Grid, agents: Sequence[Agent], time_limit_s: float, seed: int = 0) -> PlanResult:
    """One-shot LaCAM with a time limit, counting its set-up (distance tables) too."""
    deadline = time.monotonic() + time_limit_s
    return LaCAM(grid, agents, seed).run(deadline)
