"""Benchmark the v3 planner against v2's on the same layouts.

For each suite, every layout is solved by both planners with the same time
budget. Reported per planner:
- solved: share of layouts solved within the budget (by measured wall time)
- p50 / p95 / p99: solve time over all layouts, failures included
- worst overrun: how far past the budget the planner ran before returning
- v2 deadlocks: v2 plans whose dependency graph has a cycle (a rotation)

v2 runs with its node cap lifted, so only the time budget limits it. Its A*
can't be interrupted, so it may overrun. Congestion is off for v2.

Usage (from v3-live-replanning/):
    python scripts/benchmark.py                 # 30 layouts per row, 100 ms
    python scripts/benchmark.py --seeds 10 --budget-ms 200
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(V3))
sys.path.append(str(V3.parent / "v2-cbs-robot"))  # after v3, so v3's tests package wins

from planner import Agent, make_grid, solve  # noqa: E402
from tests.checks import action_dependency_graph_has_cycle, collisions  # noqa: E402

from cbs_sim import cbs as v2_cbs  # noqa: E402
from cbs_sim.grid import Grid as V2Grid  # noqa: E402
from cbs_sim.types import Agent as V2Agent, Cell as V2Cell  # noqa: E402

# (name, rows, cols, density, robots)
SUITES = [
    ("v2 map 22×16, 10% walls", 16, 22, 0.10, 8),
    ("v2 map 22×16, 20% walls", 16, 22, 0.20, 8),
    ("v2 map 22×16, 30% walls", 16, 22, 0.30, 8),
    ("tabletop 12×8, 10% walls", 8, 12, 0.10, 6),
    ("tabletop 12×8, 10% walls", 8, 12, 0.10, 8),
    ("tabletop 12×8, 20% walls", 8, 12, 0.20, 6),
    ("tabletop 12×8, 20% walls", 8, 12, 0.20, 8),
]


def layout(rows, cols, density, robots, seed):
    grid = make_grid(rows, cols, density, seed)
    rng = random.Random(seed * 7919 + robots)
    cells = rng.sample(grid.free_cells(), 2 * robots)
    agents = [Agent(f"A{i + 1}", cells[i], cells[robots + i]) for i in range(robots)]
    return grid, agents


def run_v3(grid, agents, budget_s):
    t0 = time.perf_counter()
    r = solve(grid, agents, budget_s)
    ms = (time.perf_counter() - t0) * 1000
    return ms, (r.paths if r.status == "solved" else None), r.cost


def run_v2(grid, agents, budget_s):
    g = V2Grid(grid.rows, grid.cols)
    g.obstacles = {f"{x},{y}" for x, y in grid.blocked}
    v2_agents = [V2Agent(a.id, a.id, "#000", V2Cell(*a.start), V2Cell(*a.goal)) for a in agents]
    t0 = time.perf_counter()
    r = v2_cbs.solve_cbs(g, v2_agents, None, 0.0, max_nodes=10**9,
                         max_time_ms=budget_s * 1000, max_t=max(60, grid.rows * grid.cols))
    ms = (time.perf_counter() - t0) * 1000
    if r.solution is None:
        return ms, None, None
    paths = {k: [(c.x, c.y) for c in p] for k, p in r.solution.items()}
    return ms, paths, int(r.total_cost)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q / 100 * (len(values) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--budget-ms", type=float, default=100)
    args = ap.parse_args()
    budget_s = args.budget_ms / 1000

    print(f"Budget {args.budget_ms:.0f} ms, {args.seeds} layouts per row.\n")
    print("| Layouts | Robots | Planner | Solved | p50 ms | p95 ms | p99 ms | Worst overrun ms | Notes |")
    print("|---|---|---|---|---|---|---|---|---|")
    totals = {"v2": [0, 0], "v3": [0, 0]}
    for name, rows, cols, density, robots in SUITES:
        rows_out = {}
        costs_equal = costs_v3_higher = both = v2_cycles = bad = 0
        for planner, fn in (("v2", run_v2), ("v3", run_v3)):
            times, solved = [], 0
            for seed in range(1, args.seeds + 1):
                grid, agents = layout(rows, cols, density, robots, seed)
                ms, paths, cost = fn(grid, agents, budget_s)
                times.append(ms)
                ok = paths is not None and ms <= args.budget_ms * 1.0
                if paths is not None and collisions(paths):
                    bad += 1
                if ok:
                    solved += 1
                rows_out.setdefault(seed, {})[planner] = (paths if ok else None, cost)
                if planner == "v2" and paths is not None and action_dependency_graph_has_cycle(paths):
                    v2_cycles += 1
            totals[planner][0] += solved
            totals[planner][1] += args.seeds
            rows_out[planner] = (solved, times)
        for seed in range(1, args.seeds + 1):
            (p2, c2), (p3, c3) = rows_out[seed]["v2"], rows_out[seed]["v3"]
            if p2 is not None and p3 is not None:
                both += 1
                costs_equal += c2 == c3
                costs_v3_higher += c3 > c2
        for planner in ("v2", "v3"):
            solved, times = rows_out[planner]
            note = ""
            if planner == "v2" and v2_cycles:
                note = f"{v2_cycles} plan(s) would deadlock"
            if planner == "v3":
                note = f"cost same as v2 on {costs_equal}/{both} solved by both"
                if costs_v3_higher:
                    note += f", higher on {costs_v3_higher} (rotation-free)"
            if bad:
                note += f"; {bad} plan(s) with collisions!"
            overrun = max(0.0, max(times) - args.budget_ms)
            print(f"| {name} | {robots} | {planner} | {solved}/{args.seeds} | {pct(times, 50):.0f} | "
                  f"{pct(times, 95):.0f} | {pct(times, 99):.0f} | {overrun:.0f} | {note} |")
    print()
    for planner, (s, n) in totals.items():
        print(f"{planner}: solved {s}/{n} ({100 * s / n:.0f}%) within {args.budget_ms:.0f} ms")


if __name__ == "__main__":
    main()
