"""Tests for the v3 planner core.

Ported from v2's planner tests (swap detection, corridor swap, passing lane,
A* constraints, random scenarios, connected maps), plus new ones for the time
limit, the rotation rule and the true-distance heuristic.
"""
import gc
import random
import time

import pytest

from planner import Agent, Grid, distances_to, find_conflict, free_regions, make_grid, solve
from planner.astar import space_time_astar

from .checks import action_dependency_graph_has_cycle, at, collisions, illegal_moves


def agents_from(*specs):
    return [Agent(f"A{i + 1}", start, goal) for i, (start, goal) in enumerate(specs)]


def random_agents(grid, n, rng):
    cells = rng.sample(grid.free_cells(), 2 * n)
    return [Agent(f"A{i + 1}", cells[i], cells[n + i]) for i in range(n)]


def assert_valid(result, grid, agents):
    assert result.status == "solved", result.message
    paths = result.paths
    for a in agents:
        assert paths[a.id][0] == a.start
        assert paths[a.id][-1] == a.goal
    assert collisions(paths) == []
    assert illegal_moves(paths, grid) == []
    assert not action_dependency_graph_has_cycle(paths)


# --- ported from v2 -----------------------------------------------------------

def test_find_conflict_detects_swap():
    paths = {"A": [(0, 0), (1, 0)], "B": [(1, 0), (0, 0)]}
    c = find_conflict(paths)
    assert c is not None and c.kind == "cycle" and set(c.agents) == {"A", "B"}


def test_corridor_swap_is_never_solved():
    # Two robots must swap ends of a one-cell-wide corridor: impossible.
    grid = Grid(rows=1, cols=4)
    agents = agents_from(((0, 0), (3, 0)), ((3, 0), (0, 0)))
    result = solve(grid, agents, time_limit_s=0.3)
    assert result.status in ("no_solution", "timeout")


def test_swap_with_passing_lane_is_solved_without_collisions():
    grid = Grid(rows=2, cols=4)
    agents = agents_from(((0, 0), (3, 0)), ((3, 0), (0, 0)))
    result = solve(grid, agents, time_limit_s=2)
    assert_valid(result, grid, agents)
    assert result.conflicts_resolved >= 1


def test_astar_respects_vertex_constraint():
    grid = Grid(rows=1, cols=3)
    r = space_time_astar((0, 0), (2, 0), distances_to(grid, (2, 0)), vertex={((1, 0), 1)})
    assert r.status == "found"
    assert at(r.path, 1) != (1, 0)
    assert len(r.path) == 4  # has to wait one step


def test_astar_respects_edge_constraint():
    grid = Grid(rows=1, cols=3)
    r = space_time_astar((0, 0), (2, 0), distances_to(grid, (2, 0)), edge={((0, 0), (1, 0), 0)})
    assert r.status == "found"
    assert not (r.path[0] == (0, 0) and r.path[1] == (1, 0))


@pytest.mark.parametrize("seed", range(15))
def test_random_scenarios_are_valid(seed):
    rng = random.Random(seed)
    grid = make_grid(16, 22, 0.16, seed)
    agents = random_agents(grid, 5, rng)
    result = solve(grid, agents, time_limit_s=2)
    if result.status == "timeout":
        pytest.skip("timed out for this seed")
    assert_valid(result, grid, agents)


@pytest.mark.parametrize("density", [0.0, 0.16, 0.25, 0.35])
def test_generated_maps_have_no_sealed_pockets(density):
    for seed in range(40):
        rng = random.Random(seed)
        g = make_grid(rng.randint(8, 28), rng.randint(10, 36), density, seed)
        assert len(free_regions(g)) == 1


# --- time limit -----------------------------------------------------------------

def test_astar_stops_at_an_expired_deadline():
    grid = Grid(rows=40, cols=40)
    r = space_time_astar((0, 0), (39, 39), distances_to(grid, (39, 39)),
                         vertex={((x, 20), t) for x in range(40) for t in range(0, 400, 2)},
                         deadline=time.monotonic() - 1)
    assert r.status == "timeout"


@pytest.mark.parametrize("seed", range(5))
def test_solver_respects_its_time_limit(seed):
    # Crowded tabletop: many of these take far longer than 50 ms to solve.
    rng = random.Random(seed)
    grid = make_grid(8, 12, 0.2, seed)
    agents = random_agents(grid, 14, rng)
    limit = 0.05
    # A full garbage collection over the heap that the earlier property tests leave
    # behind takes ~150 ms; this test measures the solver's deadline, not that.
    gc.collect()
    gcs = []
    cb = lambda phase, info: gcs.append((phase, info["generation"])) if phase == "start" else None
    gc.callbacks.append(cb)
    c0, t0 = time.process_time(), time.monotonic()
    result = solve(grid, agents, time_limit_s=limit)
    elapsed, cpu = time.monotonic() - t0, time.process_time() - c0
    gc.callbacks.remove(cb)
    assert elapsed < limit + 0.05, f"overran by {(elapsed - limit) * 1000:.0f} ms (cpu {cpu * 1000:.0f} ms, gc {gcs})"
    assert result.status in ("solved", "timeout", "no_solution")
    if result.status == "solved":
        assert_valid(result, grid, agents)


# --- rotations ------------------------------------------------------------------

# Four robots around a 2x2 block, each wanting the next cell clockwise.
ROTATION = (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0)))


def test_plain_cbs_would_return_a_rotation():
    # Shows the problem the rule fixes: without it, the plan is one rotation step,
    # and its dependency graph has a cycle, so an executor would deadlock.
    grid = Grid(rows=2, cols=2)
    agents = agents_from(*ROTATION)
    result = solve(grid, agents, time_limit_s=1, forbid_rotations=False)
    assert result.status == "solved"
    assert collisions(result.paths) == []
    assert action_dependency_graph_has_cycle(result.paths)


def test_find_conflict_reports_a_rotation():
    paths = {a.id: [a.start, a.goal] for a in agents_from(*ROTATION)}
    c = find_conflict(paths)
    assert c is not None and c.kind == "cycle" and len(c.agents) == 4


def test_rotation_in_a_full_2x2_block_is_never_returned():
    # No free cell: a rotation is the only way, so there's no valid plan.
    grid = Grid(rows=2, cols=2)
    result = solve(grid, agents_from(*ROTATION), time_limit_s=0.3)
    assert result.status in ("no_solution", "timeout")


def test_rotation_with_a_free_column_is_solved_without_cycles():
    # Same four robots with a free column to the right: a rotation-free plan exists.
    grid = Grid(rows=2, cols=3)
    agents = agents_from(*ROTATION)
    result = solve(grid, agents, time_limit_s=2)
    assert_valid(result, grid, agents)


def test_following_is_still_allowed():
    # A robot may move into the cell another is leaving, in the same step.
    grid = Grid(rows=1, cols=4)
    agents = agents_from(((1, 0), (2, 0)), ((0, 0), (1, 0)))
    result = solve(grid, agents, time_limit_s=1)
    assert_valid(result, grid, agents)
    assert result.cost == 2 and result.conflicts_resolved == 0


# --- heuristic and pre-checks ---------------------------------------------------

def test_true_distance_heuristic_follows_walls():
    # A wall with one gap at the bottom: Manhattan distance says 2, the true distance is 12.
    grid = Grid(rows=6, cols=3, blocked={(1, y) for y in range(5)})
    d = distances_to(grid, (2, 0))
    assert d[(0, 0)] == 12
    assert (1, 0) not in d


def test_optimal_cost_is_unchanged():
    # Sum of arrival times on an open grid equals the sum of shortest distances
    # when robots don't interfere.
    grid = Grid(rows=5, cols=5)
    agents = agents_from(((0, 0), (4, 0)), ((0, 4), (4, 4)))
    result = solve(grid, agents, time_limit_s=1)
    assert result.cost == 8


def test_unreachable_goal_is_reported_fast():
    grid = Grid(rows=3, cols=3, blocked={(1, 0), (0, 1)})  # (0, 0) is walled in
    agents = agents_from(((2, 2), (0, 0)))
    result = solve(grid, agents, time_limit_s=1)
    assert result.status == "unreachable"
    assert result.elapsed_ms < 50


def test_shared_goal_is_invalid():
    grid = Grid(rows=3, cols=3)
    agents = agents_from(((0, 0), (2, 2)), ((0, 2), (2, 2)))
    assert solve(grid, agents, time_limit_s=1).status == "invalid"


# --- M1 part 2: target reasoning, MDDs, cardinal conflicts, tie-breaking ---------

from planner.cbs import find_all_conflicts  # noqa: E402
from planner.mdd import build_mdd  # noqa: E402


def corridor_with_side_cell():
    # Row y=0 is a corridor x=0..9; (5, 1) is a side cell under it.
    blocked = {(x, 1) for x in range(10) if x != 5}
    grid = Grid(rows=2, cols=10, blocked=blocked)
    # B parks on (5, 0) at t=1; A has to pass through (5, 0) at t=5.
    agents = [Agent("A", (0, 0), (9, 0)), Agent("B", (5, 1), (5, 0))]
    return grid, agents


def test_target_conflict_is_detected():
    paths = {"A": [(x, 0) for x in range(10)], "B": [(5, 1), (5, 0)]}
    conflicts = find_all_conflicts(paths, goals={"A": (9, 0), "B": (5, 0)})
    assert [(c.kind, c.agents, c.time) for c in conflicts] == [("target", ("A", "B"), 5)]


def test_target_reasoning_needs_fewer_nodes_for_the_same_cost():
    grid, agents = corridor_with_side_cell()
    plain = solve(grid, agents, 2, prioritize=False, targets=False, tiebreak=False)
    smart = solve(grid, agents, 2, prioritize=False, targets=True, tiebreak=False)
    assert_valid(plain, grid, agents)
    assert_valid(smart, grid, agents)
    assert plain.cost == smart.cost == 15     # A: 9 steps, B waits for A and arrives at 6
    assert smart.nodes_expanded < plain.nodes_expanded


def test_astar_min_arrival_means_a_real_move_onto_the_goal():
    grid = Grid(rows=1, cols=3)
    r = space_time_astar((0, 0), (0, 0), distances_to(grid, (0, 0)), min_arrival=3)
    assert r.status == "found"
    assert r.path[-1] == (0, 0) and r.path[-2] != (0, 0)   # arrived by moving, not by waiting
    assert len(r.path) - 1 == 3


def test_astar_avoid_from_blocks_a_cell_for_good():
    grid = Grid(rows=1, cols=5)
    d = distances_to(grid, (4, 0))
    assert space_time_astar((0, 0), (4, 0), d, avoid_from={(2, 0): 3}).path == [(x, 0) for x in range(5)]
    assert space_time_astar((0, 0), (4, 0), d, avoid_from={(2, 0): 1}).status == "no_path"


def test_mdd_width_one_in_a_corridor_and_wider_in_the_open():
    corridor = Grid(rows=1, cols=5)
    levels = build_mdd((0, 0), (4, 0), 4, distances_to(corridor, (4, 0)), frozenset(), frozenset(), {})
    assert all(len(level) == 1 for level in levels)
    open_grid = Grid(rows=3, cols=3)
    levels = build_mdd((0, 0), (2, 2), 4, distances_to(open_grid, (2, 2)), frozenset(), frozenset(), {})
    assert [len(level) for level in levels] == [1, 2, 3, 2, 1]


SWITCHES = [dict(prioritize=p, targets=t, tiebreak=b) for p in (False, True) for t in (False, True) for b in (False, True)]


@pytest.mark.parametrize("seed", range(12))
def test_speed_ups_never_change_the_optimal_cost(seed):
    rng = random.Random(seed)
    grid = make_grid(8, 12, 0.15, seed)
    agents = random_agents(grid, 6, rng)
    costs = set()
    for sw in SWITCHES:
        r = solve(grid, agents, 3, **sw)
        if r.status == "solved":
            assert_valid(r, grid, agents)
            costs.add(r.cost)
    assert len(costs) <= 1, f"different optimal costs: {costs}"
