"""Tests for the CBS planner and the space-time A* low-level search."""
import random

import pytest

from cbs_sim.api import SimulatorAPI
from cbs_sim.astar import a_star_low_level
from cbs_sim.cbs import find_first_conflict, solve_cbs
from cbs_sim.grid import Grid
from cbs_sim.types import Agent, Cell, EdgeConstraint, VertexConstraint


def make_agent(aid, start, goal):
    return Agent(id=aid, label=aid, color="#888888", start=Cell(*start), goal=Cell(*goal))


def at(path, t):
    """Position at time t; agents stay at their goal after arriving."""
    return path[min(t, len(path) - 1)]


def collisions(solution):
    """Independent checker: every vertex and swap collision in a solution."""
    found = []
    ids = list(solution)
    horizon = max(len(p) for p in solution.values())
    for t in range(horizon):
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                pa, pb = solution[a], solution[b]
                if at(pa, t) == at(pb, t):
                    found.append(("vertex", a, b, t))
                if at(pa, t) == at(pb, t + 1) and at(pb, t) == at(pa, t + 1) and at(pa, t) != at(pa, t + 1):
                    found.append(("edge", a, b, t))
    return found


def test_find_first_conflict_detects_swap():
    sol = {
        "A": [Cell(0, 0), Cell(1, 0)],
        "B": [Cell(1, 0), Cell(0, 0)],
    }
    agents = [make_agent("A", (0, 0), (1, 0)), make_agent("B", (1, 0), (0, 0))]
    conflict = find_first_conflict(sol, agents)
    assert conflict is not None
    assert conflict.kind == "edge"


def test_corridor_swap_has_no_solution():
    # Two agents must swap ends of a one-cell-wide corridor: impossible.
    grid = Grid(rows=1, cols=4)
    agents = [make_agent("A", (0, 0), (3, 0)), make_agent("B", (3, 0), (0, 0))]
    result = solve_cbs(grid, agents, None, 0.0, max_nodes=200, max_time_ms=2000, max_t=20)
    assert result.solution is None


def test_swap_with_passing_lane_is_solved_without_collisions():
    grid = Grid(rows=2, cols=4)
    agents = [make_agent("A", (0, 0), (3, 0)), make_agent("B", (3, 0), (0, 0))]
    result = solve_cbs(grid, agents, None, 0.0)
    assert result.solution is not None
    assert result.conflicts_detected >= 1
    assert collisions(result.solution) == []


def test_astar_respects_vertex_constraint():
    grid = Grid(rows=1, cols=3)
    blocked = VertexConstraint(agent_id="A", cell=Cell(1, 0), time=1)
    r = a_star_low_level(grid, Cell(0, 0), Cell(2, 0), [blocked], "A", None, 0.0)
    assert r.path is not None
    assert at(r.path, 1) != Cell(1, 0)
    assert len(r.path) == 4  # has to wait one step


def test_astar_respects_edge_constraint():
    grid = Grid(rows=1, cols=3)
    blocked = EdgeConstraint(agent_id="A", from_cell=Cell(0, 0), to_cell=Cell(1, 0), time=0)
    r = a_star_low_level(grid, Cell(0, 0), Cell(2, 0), [blocked], "A", None, 0.0)
    assert r.path is not None
    assert not (r.path[0] == Cell(0, 0) and r.path[1] == Cell(1, 0))


@pytest.mark.parametrize("seed", range(15))
def test_random_scenarios_have_no_collisions(seed):
    random.seed(seed)
    api = SimulatorAPI()
    api.request("PUT", "/config", {"congestion_mode": "off"})
    api.request("POST", "/agents/shuffle", {"count": 5})
    api.request("POST", "/plan")
    if api.solution is None:
        pytest.skip("no plan: node budget hit, or a random goal is unreachable")
    assert collisions(api.solution) == []
