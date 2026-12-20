"""Benchmark the v3 planner against v2's on the same layouts.

Planners compared, all with the same time budget:
- v2:        v2's CBS, node cap lifted and congestion off, so only time limits it.
             Its A* can't be interrupted, so it may overrun the budget.
- v3 basic:  v3 with the M1 part 2 speed-ups switched off (as in part 1).
- v3:        v3 CBS with cardinal-conflict priority, target reasoning and tie-breaking.
- lacam:     v3's LaCAM alone (fast, complete, not optimal).
- chain:     the fallback chain: LaCAM for half the budget, then CBS for the rest.

Per row: share solved within the budget (by measured wall time), p95 solve time
over all layouts (failures included), and notes: whether plan costs match v2's,
v2 plans that contain a rotation (an executor would deadlock), and collisions.

Suites: random layouts from v2's map generator, and, if downloaded with
scripts/fetch_movingai.py, maps from the MovingAI MAPF benchmark (Stern et al.
2019): the first k start/goal pairs of each "random" scenario file.

Usage (from v3-live-replanning/):
    python scripts/benchmark.py                       # both suites, 100 ms
    python scripts/benchmark.py --suite movingai --budget-ms 1000
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
DATA = V3 / "data" / "movingai"
sys.path.insert(0, str(V3))
sys.path.append(str(V3.parent / "v2-cbs-robot"))  # after v3, so v3's tests package wins

from planner import Agent, Grid, make_grid, plan, solve, solve_lacam  # noqa: E402
from tests.checks import action_dependency_graph_has_cycle, collisions  # noqa: E402

from cbs_sim import cbs as v2_cbs  # noqa: E402
from cbs_sim.grid import Grid as V2Grid  # noqa: E402
from cbs_sim.types import Agent as V2Agent, Cell as V2Cell  # noqa: E402

# (name, rows, cols, density, robots)
RANDOM_SUITES = [
    ("22×16, 10% walls", 16, 22, 0.10, 8),
    ("22×16, 20% walls", 16, 22, 0.20, 8),
    ("22×16, 30% walls", 16, 22, 0.30, 8),
    ("tabletop 12×8, 10% walls", 8, 12, 0.10, 6),
    ("tabletop 12×8, 10% walls", 8, 12, 0.10, 8),
    ("tabletop 12×8, 20% walls", 8, 12, 0.20, 6),
    ("tabletop 12×8, 20% walls", 8, 12, 0.20, 8),
]

# (map name, robot counts)
MOVINGAI_SUITES = [
    ("empty-16-16", (8, 16, 24)),
    ("random-32-32-10", (8, 16, 24)),
    ("random-32-32-20", (8, 16)),
    ("room-32-32-4", (8, 16)),
]

ALL_PLANNERS = ("v2", "v3 basic", "v3", "lacam", "chain")
PLANNERS = ["v2", "v3 basic", "v3"]   # set from --planners


# --- layouts ----------------------------------------------------------------------

def random_layout(rows, cols, density, robots, seed):
    grid = make_grid(rows, cols, density, seed)
    rng = random.Random(seed * 7919 + robots)
    cells = rng.sample(grid.free_cells(), 2 * robots)
    return grid, [Agent(f"A{i + 1}", cells[i], cells[robots + i]) for i in range(robots)]


def load_map(name):
    lines = (DATA / f"{name}.map").read_text().splitlines()
    height = int(lines[1].split()[1])
    width = int(lines[2].split()[1])
    rows = lines[4:4 + height]
    blocked = {(x, y) for y, row in enumerate(rows) for x, ch in enumerate(row) if ch not in ".GS"}
    return Grid(height, width, blocked)


def movingai_layout(name, robots, scen):
    grid = load_map(name)
    lines = (DATA / f"{name}-random-{scen}.scen").read_text().splitlines()[1:]
    agents = []
    for i, line in enumerate(lines[:robots]):
        f = line.split("\t")
        agents.append(Agent(f"A{i + 1}", (int(f[4]), int(f[5])), (int(f[6]), int(f[7]))))
    return grid, agents


# --- planners ---------------------------------------------------------------------

def run(planner, grid, agents, budget_s):
    if planner == "v2":
        return run_v2(grid, agents, budget_s)
    basic = planner == "v3 basic"
    t0 = time.perf_counter()
    if planner == "lacam":
        r = solve_lacam(grid, agents, budget_s)
    elif planner == "chain":
        r, _ = plan(grid, agents, budget_s)
    else:
        r = solve(grid, agents, budget_s, prioritize=not basic, targets=not basic, tiebreak=not basic)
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


# --- reporting --------------------------------------------------------------------

def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q / 100 * (len(values) - 1))))]


def bench_row(label, robots, layouts, budget_ms, totals):
    budget_s = budget_ms / 1000
    solved = {p: {} for p in PLANNERS}
    times = {p: [] for p in PLANNERS}
    v2_rotations = bad = 0
    for key, (grid, agents) in layouts:
        for p in PLANNERS:
            ms, paths, cost = run(p, grid, agents, budget_s)
            times[p].append(ms)
            if paths is not None and collisions(paths):
                bad += 1
            if paths is not None and ms <= budget_ms:
                solved[p][key] = cost
            if p == "v2" and paths is not None and action_dependency_graph_has_cycle(paths):
                v2_rotations += 1
    n = len(layouts)
    for p in PLANNERS:
        totals[p][0] += len(solved[p])
        totals[p][1] += n
    notes = []
    if "v2" in PLANNERS and "v3" in PLANNERS:
        both = [k for k in solved["v2"] if k in solved["v3"]]
        same = sum(solved["v2"][k] == solved["v3"][k] for k in both)
        notes.append(f"cost = v2 on {same}/{len(both)}")
    if "lacam" in PLANNERS and "v3" in PLANNERS:
        both = [k for k in solved["lacam"] if k in solved["v3"]]
        if both:
            extra = sum(solved["lacam"][k] for k in both) / sum(solved["v3"][k] for k in both) - 1
            notes.append(f"LaCAM cost +{100 * extra:.0f}% vs optimal on {len(both)}")
    if "chain" in PLANNERS and "v3" in PLANNERS:
        both = [k for k in solved["chain"] if k in solved["v3"]]
        if both:
            optimal = sum(solved["chain"][k] == solved["v3"][k] for k in both)
            notes.append(f"chain optimal on {optimal}/{len(both)}")
    if v2_rotations:
        notes.append(f"{v2_rotations} v2 plan(s) with a rotation")
    if bad:
        notes.append(f"{bad} plan(s) with collisions!")
    solved_txt = " / ".join(f"{len(solved[p])}/{n}" for p in PLANNERS)
    p95_txt = " / ".join(f"{pct(times[p], 95):.0f}" for p in PLANNERS)
    worst = max(0.0, max(max(times[p]) for p in PLANNERS if p != "v2") - budget_ms)
    print(f"| {label} | {robots} | {solved_txt} | {p95_txt} | {worst:.0f} | {'; '.join(notes)} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30, help="random layouts per row")
    ap.add_argument("--scenarios", type=int, default=10, help="MovingAI scenario files per row (max 25)")
    ap.add_argument("--budget-ms", type=float, default=100)
    ap.add_argument("--suite", choices=("all", "random", "movingai"), default="all")
    ap.add_argument("--planners", default="v2,v3 basic,v3",
                    help=f"comma-separated, from: {', '.join(ALL_PLANNERS)}")
    args = ap.parse_args()
    PLANNERS[:] = [p.strip() for p in args.planners.split(",")]
    assert all(p in ALL_PLANNERS for p in PLANNERS), PLANNERS

    totals = {p: [0, 0] for p in PLANNERS}
    names = " / ".join(PLANNERS)
    header = (f"| Layouts | Robots | Solved: {names} | p95 ms: {names} "
              "| v3 worst overrun ms | Notes |\n|---|---|---|---|---|---|")
    print(f"Budget {args.budget_ms:.0f} ms.\n")

    if args.suite in ("all", "random"):
        print(f"Random layouts ({args.seeds} per row):\n\n{header}")
        for name, rows, cols, density, robots in RANDOM_SUITES:
            layouts = [(s, random_layout(rows, cols, density, robots, s)) for s in range(1, args.seeds + 1)]
            bench_row(name, robots, layouts, args.budget_ms, totals)
        print()

    if args.suite in ("all", "movingai"):
        if not (DATA / "empty-16-16.map").exists():
            print("MovingAI maps not found: run scripts/fetch_movingai.py first.\n")
        else:
            print(f"MovingAI maps ({args.scenarios} random scenarios per row):\n\n{header}")
            for name, counts in MOVINGAI_SUITES:
                for k in counts:
                    layouts = [(s, movingai_layout(name, k, s)) for s in range(1, args.scenarios + 1)]
                    bench_row(name, k, layouts, args.budget_ms, totals)
            print()

    for p, (s, n) in totals.items():
        print(f"{p}: solved {s}/{n} ({100 * s / n:.0f}%) within {args.budget_ms:.0f} ms")


if __name__ == "__main__":
    main()
