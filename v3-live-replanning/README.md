# v3: live replanning (in progress)

v3 will let robots keep moving and replan while the map changes, first from mouse clicks, later from a camera. The full plan is in [PLAN.md](PLAN.md), and the research reviews behind it are in [REVIEW.md](REVIEW.md).

## Status

**M1, part 1 is done:** the planner core.

- CBS with space-time A*, ported from v2 without the congestion term.
- A hard time limit: CBS and A* both check the clock, so the solver returns within a couple of milliseconds of its budget. v2 stopped on a node count instead.
- No rotation cycles: plans where robots move in a closed loop in one step (for example four robots circling a 2×2 block) count as conflicts. A dependency-graph executor would deadlock on them. Following a robot into the cell it's leaving is still allowed.
- True-distance heuristic (a backward search from each goal), so A* isn't misled by walls.
- A heap for the CBS open list.
- Clear outcomes: `solved`, `timeout`, `no_solution` (the search proved there is none), `unreachable` or `invalid` (shared or blocked start or goal).

Still to do in M1: splitting on cardinal conflicts first, tie-breaking toward fewer conflicts, reasoning about robots parked on their goals, and the standard MovingAI benchmark maps.

## Run

From this folder, with the repository's venv active:

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest tests
```

```bash
python scripts/benchmark.py
```

## Benchmark: v3 vs v2

30 random layouts per row, 100 ms budget, on this laptop (single process). "Solved" counts only plans returned within the budget. v2 ran with its node cap lifted and congestion off, so only the time budget limited it.

| Layouts | Robots | v2 solved | v3 solved | v2 p95 ms | v3 p95 ms |
|---|---|---|---|---|---|
| 22×16, 10% walls | 8 | 28/30 | 30/30 | 101 | 17 |
| 22×16, 20% walls | 8 | 20/30 | 28/30 | 108 | 101 |
| 22×16, 30% walls | 8 | 7/30 | 16/30 | 108 | 101 |
| tabletop 12×8, 10% walls | 6 | 29/30 | 30/30 | 47 | 8 |
| tabletop 12×8, 10% walls | 8 | 27/30 | 29/30 | 100 | 22 |
| tabletop 12×8, 20% walls | 6 | 22/30 | 25/30 | 104 | 101 |
| tabletop 12×8, 20% walls | 8 | 15/30 | 20/30 | 103 | 102 |
| **All** | | **148/210 (70%)** | **178/210 (85%)** | | |

- Every layout v2 solved, v3 solved too, and on all 148 the plan cost was identical. The speed-up doesn't cost plan quality.
- v3 returned at most 2 ms past its budget; v2 ran up to 10 ms over, because its A* can't be interrupted.
- None of v2's plans on these layouts contained a rotation. Rotations are rare in random layouts, but [tests/test_planner.py](tests/test_planner.py) shows one that plain CBS returns and v3 rules out.
- A p95 of about 100 ms means at least 5% of layouts ran to the budget. On the two hardest rows, 13 of the 24 layouts v3 missed were solved with a 2 s budget, so they are hard rather than impossible. That's what the rest of M1 targets.

Numbers vary by machine; run the script to reproduce them.
