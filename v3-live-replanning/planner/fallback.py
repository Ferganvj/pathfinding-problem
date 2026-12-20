"""The fallback chain: CBS first, then LaCAM, within one time budget.

CBS gives optimal plans but can run out of time on crowded maps. LaCAM finds a
valid plan much faster, though not the shortest, and its search can be continued
on a later call. The engine (M2a part 2) adds the last step: if neither has a
plan, robots hold.
"""
from __future__ import annotations

import time
from typing import Optional, Sequence, Tuple

from .cbs import Agent, PlanResult, solve
from .grid import Grid
from .lacam import LaCAM

FINAL = ("solved", "no_solution", "unreachable", "invalid")


def plan(grid: Grid, agents: Sequence[Agent], budget_s: float, cbs_share: float = 0.5,
         lacam: Optional[LaCAM] = None) -> Tuple[PlanResult, Optional[LaCAM]]:
    """Try CBS for `cbs_share` of the budget, then LaCAM for the rest.

    Returns the result and the LaCAM search, if one was started. If the result is
    "timeout", pass that search back in on the next call (same map and robots) to
    continue it instead of starting again. `result.planner` says which planner answered.
    """
    deadline = time.monotonic() + budget_s
    if lacam is None:
        r = solve(grid, agents, budget_s * cbs_share)
        if r.status in FINAL:
            return r, None
        lacam = LaCAM(grid, agents)
    return lacam.run(deadline), lacam
