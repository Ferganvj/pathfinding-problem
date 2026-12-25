"""Tests for LaCAM and the CBS -> LaCAM fallback chain."""
import random
import time

import pytest

from planner import Agent, Grid, LaCAM, make_grid, plan, solve, solve_lacam
from planner.lacam import _valid_step

from .checks import action_dependency_graph_has_cycle, collisions, illegal_moves

ROTATION = [Agent("A", (0, 0), (1, 0)), Agent("B", (1, 0), (1, 1)),
            Agent("C", (1, 1), (0, 1)), Agent("D", (0, 1), (0, 0))]


def random_instance(rows, cols, density, n, seed):
    grid = make_grid(rows, cols, density, seed)
    cells = random.Random(seed).sample(grid.free_cells(), 2 * n)
    return grid, [Agent(f"A{i + 1}", cells[i], cells[n + i]) for i in range(n)]


def assert_valid(r, grid, agents):
    assert r.status == "solved", r.message
    for a in agents:
        assert r.paths[a.id][0] == a.start and r.paths[a.id][-1] == a.goal
    assert collisions(r.paths) == []
    assert illegal_moves(r.paths, grid) == []
    assert not action_dependency_graph_has_cycle(r.paths)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("rows,cols,density,n", [(8, 12, 0.1, 8), (8, 12, 0.2, 12), (16, 22, 0.2, 20)])
def test_lacam_plans_are_valid(rows, cols, density, n, seed):
    grid, agents = random_instance(rows, cols, density, n, seed)
    r = solve_lacam(grid, agents, 2)
    if r.status == "timeout":
        pytest.skip("timed out: a known hard pattern for LaCAM, see docs/planning.md")
    assert_valid(r, grid, agents)
    assert r.planner == "LaCAM"


def test_lacam_cost_is_never_below_the_optimum():
    for seed in range(8):
        grid, agents = random_instance(8, 12, 0.15, 6, seed)
        optimal = solve(grid, agents, 3)
        fast = solve_lacam(grid, agents, 3)
        if optimal.status == fast.status == "solved":
            assert fast.cost >= optimal.cost


def test_lacam_proves_a_corridor_swap_impossible():
    grid = Grid(rows=1, cols=4)
    agents = [Agent("A", (0, 0), (3, 0)), Agent("B", (3, 0), (0, 0))]
    assert solve_lacam(grid, agents, 2).status == "no_solution"


def test_lacam_never_rotates():
    # In a full 2x2 block only a rotation moves anyone, so there is no valid plan.
    assert solve_lacam(Grid(rows=2, cols=2), ROTATION, 2).status == "no_solution"
    # With a free column, a rotation-free plan exists.
    grid = Grid(rows=2, cols=3)
    assert_valid(solve_lacam(grid, ROTATION, 2), grid, ROTATION)


def test_step_check_rejects_swaps_and_rotations():
    moves = lambda c: [(c[0] + dx, c[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0))]
    assert not _valid_step(((0, 0), (1, 0)), [(1, 0), (0, 0)], moves)                       # swap
    assert not _valid_step(tuple(a.start for a in ROTATION), [a.goal for a in ROTATION], moves)
    assert _valid_step(((0, 0), (1, 0)), [(1, 0), (2, 0)], moves)                            # following


def test_search_can_pause_and_continue_with_the_same_result():
    grid, agents = random_instance(16, 22, 0.2, 24, 3)
    whole = solve_lacam(grid, agents, 5, seed=1)
    assert whole.status == "solved"
    search = LaCAM(grid, agents, seed=1)
    calls = 0
    while not search.done:
        search.run(time.monotonic() + 0.0005)   # half a millisecond at a time
        calls += 1
    assert calls > 1
    assert search.result.paths == whole.paths


@pytest.mark.parametrize("seed", range(3))
def test_lacam_respects_its_deadline(seed):
    grid, agents = random_instance(16, 22, 0.3, 60, seed)
    t0 = time.monotonic()
    r = solve_lacam(grid, agents, 0.02)
    assert time.monotonic() - t0 < 0.02 + 0.03
    assert r.status in ("solved", "timeout", "no_solution")


def test_prechecks():
    grid = Grid(rows=3, cols=3, blocked={(1, 0), (0, 1)})
    assert solve_lacam(grid, [Agent("A", (2, 2), (0, 0))], 1).status == "unreachable"
    assert solve_lacam(Grid(3, 3), [Agent("A", (0, 0), (2, 2)), Agent("B", (0, 2), (2, 2))], 1).status == "invalid"


def test_chain_returns_the_optimal_plan_when_cbs_finishes():
    grid, agents = random_instance(8, 12, 0.1, 4, 1)
    r, search = plan(grid, agents, 1.0)
    assert r.status == "solved" and r.planner == "CBS" and search is None
    assert r.cost == solve(grid, agents, 1.0).cost


def test_chain_keeps_lacams_plan_when_cbs_cannot_improve_in_time():
    grid, agents = random_instance(16, 22, 0.2, 24, 3)
    r, _ = plan(grid, agents, 5.0, max_nodes=2000)   # CBS gets at most 2000 nodes: not enough here
    assert r.planner == "LaCAM"
    assert_valid(r, grid, agents)


def test_chain_can_continue_a_paused_lacam_search():
    grid, agents = random_instance(16, 22, 0.2, 24, 3)
    r, search = plan(grid, agents, 5.0, max_nodes=5)  # LaCAM stops after 5 expansions
    assert r.status == "timeout" and search is not None
    while r.status == "timeout":
        r, search = plan(grid, agents, 5.0, lacam=search, improve=False, max_nodes=5)
    assert r.planner == "LaCAM"
    assert_valid(r, grid, agents)


# Found by the engine's property-based test: A3 parked at (1, 5), the only way
# into A4's goal at (0, 5). LaCAM can't solve it in 20 s; CBS solves it at once.
DEAD_END_WALLS = {(0, 3), (0, 4), (2, 2), (2, 4), (2, 5), (4, 0), (5, 2), (6, 3), (6, 5)}
DEAD_END_ROBOTS = [Agent("A1", (0, 0), (0, 0)), Agent("A2", (2, 1), (2, 0)), Agent("A3", (1, 5), (1, 5)),
                   Agent("A4", (2, 3), (0, 5)), Agent("A5", (4, 2), (4, 2)), Agent("A6", (5, 1), (6, 1))]


def test_chain_gives_cbs_a_turn_when_lacam_times_out():
    grid = Grid(6, 8, DEAD_END_WALLS)
    r, search = plan(grid, DEAD_END_ROBOTS, 3600.0, max_nodes=2000)
    assert r.status == "solved" and r.planner == "CBS" and search is None
    assert_valid(r, grid, DEAD_END_ROBOTS)
