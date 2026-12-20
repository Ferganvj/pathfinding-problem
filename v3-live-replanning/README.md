# v3: live replanning (in progress)

v3 will let robots keep moving and replan while the map changes, first from mouse clicks, later from a camera. The full plan is in [PLAN.md](PLAN.md), and the research reviews behind it are in [REVIEW.md](REVIEW.md).

## Status

**M1 is done:** the planner core.

- CBS with space-time A*, ported from v2 without the congestion term.
- **A hard time limit.** CBS and A* both check the clock, so the solver returns within a few milliseconds of its budget. v2 stopped on a node count instead.
- **No rotation cycles.** Plans where robots move in a closed loop in one step (for example four robots circling a 2×2 block) count as conflicts, because a dependency-graph executor would deadlock on them. Following a robot into the cell it's leaving is still allowed.
- **True-distance heuristic** (a backward search from each goal), so A* isn't misled by walls.
- **Cardinal conflicts first** (Boyarski et al. 2015). CBS splits first on conflicts where every shortest path of both robots is affected, found with MDDs, then on semi-cardinal ones.
- **Target reasoning** (Li et al. 2020). When a robot passes through a cell where another robot is parked on its goal, CBS branches on "the parked robot arrives later" or "the other robot never enters that cell again", instead of pushing the conflict back one step at a time.
- **Tie-breaking** toward nodes with fewer conflicts.
- **Clear outcomes:** `solved`, `timeout`, `no_solution` (the search proved there is none), `unreachable`, or `invalid` (shared or blocked start or goal).

Each speed-up can be switched off (`solve(..., prioritize=False, targets=False, tiebreak=False)`). A test checks that all eight combinations give the same optimal plan cost.

**M2a, part 1 is done:** LaCAM and the fallback chain.

- **LaCAM** (Okumura, AAAI 2023), written for v3 from the papers, with PIBT (Okumura et al., AIJ 2022) generating moves. It's much faster than CBS and complete: given enough time it finds a plan if one exists, and it can prove there is none (it does for the corridor swap and the full 2×2 rotation). Its plans are valid but not the shortest.
- **Rotation-free by construction:** PIBT never proposes a move that closes a loop of robots, and every step is checked again before it's accepted.
- **Resumable:** a search can stop at a deadline and continue on the next call with the same result, as long as the map and robots haven't changed.
- **Fallback chain** (`planner.plan`): CBS for part of the budget, then LaCAM for the rest. `result.planner` says which one answered.

Next is M2a part 2: temporary goals, plan stability, the simulated clock, property-based tests and the debug viewer.

## Run

From this folder, with the repository's venv active:

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest tests
```

```bash
python scripts/fetch_movingai.py
```

```bash
python scripts/benchmark.py
```

`fetch_movingai.py` downloads four maps from the [MovingAI MAPF benchmark](https://movingai.com/benchmarks/mapf/index.html) (Stern et al. 2019) into `data/`, which git ignores, and checks each file against a pinned SHA-256. Without them, the benchmark runs the random layouts only.

## Benchmark

100 ms budget, on this laptop, in a single process. "Solved" counts only plans returned within the budget.
- **v2** ran with its node cap lifted and congestion off, so only the time budget limited it.
- **v3 basic** is v3 with the three speed-ups above switched off.

Random layouts from v2's map generator, 30 per row:

| Layouts | Robots | v2 | v3 basic | v3 |
|---|---|---|---|---|
| 22×16, 10% walls | 8 | 28/30 | 30/30 | 30/30 |
| 22×16, 20% walls | 8 | 20/30 | 28/30 | 29/30 |
| 22×16, 30% walls | 8 | 7/30 | 14/30 | 20/30 |
| tabletop 12×8, 10% walls | 6 | 29/30 | 30/30 | 30/30 |
| tabletop 12×8, 10% walls | 8 | 27/30 | 29/30 | 29/30 |
| tabletop 12×8, 20% walls | 6 | 22/30 | 24/30 | 28/30 |
| tabletop 12×8, 20% walls | 8 | 15/30 | 18/30 | 27/30 |
| **All** | | **148/210 (70%)** | **173/210 (82%)** | **193/210 (92%)** |

MovingAI maps, the first k robots of 10 "random" scenarios per row:

| Map | Robots | v2 | v3 basic | v3 |
|---|---|---|---|---|
| empty-16-16 | 8 | 10/10 | 10/10 | 10/10 |
| empty-16-16 | 16 | 4/10 | 6/10 | 9/10 |
| empty-16-16 | 24 | 0/10 | 0/10 | 6/10 |
| random-32-32-10 | 8 | 8/10 | 8/10 | 9/10 |
| random-32-32-10 | 16 | 2/10 | 5/10 | 8/10 |
| random-32-32-10 | 24 | 0/10 | 0/10 | 5/10 |
| random-32-32-20 | 8 | 9/10 | 10/10 | 10/10 |
| random-32-32-20 | 16 | 4/10 | 5/10 | 7/10 |
| room-32-32-4 | 8 | 8/10 | 8/10 | 9/10 |
| room-32-32-4 | 16 | 0/10 | 2/10 | 6/10 |
| **All** | | **45/100** | **54/100** | **79/100** |

- **Plan quality is unchanged.** Every layout v2 solved, v3 solved too, and the plan cost was identical on all of them.
- **The time limit holds.** v3 returned at most 4 ms past its budget, mostly 1–2 ms. v2's 95th-percentile time reached 185 ms on one row, because its A* can't be interrupted.
- **The speed-ups matter most on crowded maps.** For example, on the 12×8 tabletop with 20% walls and 8 robots, v3 solves 27 of 30, against 18 without the speed-ups.
- **Rotations are rare in practice.** None of v2's plans in these runs contained one. [tests/test_planner.py](tests/test_planner.py) shows a case where plain CBS returns one and v3 rules it out.

### CBS vs LaCAM

Same layouts, 100 ms budget (`python scripts/benchmark.py --planners "v3,lacam,chain"`):

| Layouts | CBS | LaCAM | Chain (CBS 50 ms, then LaCAM) |
|---|---|---|---|
| Random layouts (210) | 196 | 209 | 209 |
| MovingAI maps (100) | 79 | 100 | 98 |
| **All** | **275/310 (89%)** | **309/310 (100%)** | **307/310 (99%)** |

- LaCAM's 95th-percentile time was 80 ms or less on every row, and usually under 30 ms.
- **Plan cost:** LaCAM's plans cost 1–18% more than CBS's optimal plans, depending on the row (sum of arrival times, on layouts both solved).
- **Chain misses:** the chain missed two layouts that LaCAM alone solves, because it gives LaCAM only the second half of the budget.
- **A known hard pattern for LaCAM:** goals in a dead end whose only way in passes over other robots' goals, so the robots must arrive deepest-goal-first. One random test layout (22×16, 20 robots) has this. CBS and LaCAM both fail on it, even with 10–20 s. Planning robots one at a time, farthest from their goal first, solves it immediately. LaCAM is complete, but its search is exhaustive, and in Python it explores only about 2,000 configurations per second.

Results near the 100 ms mark vary a little between runs. Run the script to reproduce them on your machine.
