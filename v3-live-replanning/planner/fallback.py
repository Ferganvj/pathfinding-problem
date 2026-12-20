"""The fallback chain: LaCAM first for a quick valid plan, then CBS.

LaCAM almost always finds a valid plan within milliseconds, but not the shortest.
CBS finds the shortest plan, but can run out of time on crowded maps. So LaCAM
gets the first part of the budget. If it finds a plan, CBS uses the rest to try
to replace it with an optimal one. If it doesn't, CBS gets the rest of the budget
anyway: some layouts (for example a robot parked in the only entrance to another
robot's goal) are easy for CBS and very slow for LaCAM's exhaustive search. If
neither has a plan, the engine makes robots hold, and LaCAM's search is handed
back so it can continue on the next call.
"""
from __future__ import annotations

import time
from typing import Optional, Sequence, Tuple

from .cbs import Agent, PlanResult, solve
from .grid import Grid
from .lacam import LaCAM


def plan(grid: Grid, agents: Sequence[Agent], budget_s: float, lacam: Optional[LaCAM] = None,
         improve: bool = True, max_nodes: Optional[int] = None,
         lacam_share: float = 0.5, reserve: float = 0.1) -> Tuple[PlanResult, Optional[LaCAM]]:
    """Plan within `budget_s`. Returns the result and, if no plan was found yet, LaCAM's search.

    Pass that search back in on the next call (same map and robots) to continue it.
    `result.planner` says which planner answered. `improve=False` never runs CBS.
    `max_nodes` caps both searches by node count, for tests that must not depend
    on machine speed. CBS stops `reserve` (a share of the budget) early: it can run
    a few milliseconds past its own deadline, and the chain must answer in time.
    """
    t0 = time.monotonic()
    deadline = t0 + budget_s
    search = lacam if lacam is not None else LaCAM(grid, agents)
    r = search.run(t0 + budget_s * (lacam_share if improve else 1.0), max_nodes)
    if r.status in ("no_solution", "unreachable", "invalid"):
        return r, None
    cbs_deadline = deadline - budget_s * reserve
    if improve and time.monotonic() < cbs_deadline:
        c = solve(grid, agents, max(0.0, cbs_deadline - time.monotonic()), max_nodes=max_nodes)
        if c.status == "solved" and (r.status != "solved" or c.cost <= r.cost):
            c.elapsed_ms = (time.monotonic() - t0) * 1000
            return c, None
    if r.status == "solved":
        return r, None
    return r, search
