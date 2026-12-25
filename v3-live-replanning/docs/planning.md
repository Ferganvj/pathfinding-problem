# Planning

How plans are made: CBS for the shortest plan, LaCAM for a quick one, and measurements of both. [Back to the overview](../README.md).

## Planner core (M1)

- CBS with space-time A*, ported from v2 without the congestion term.
- **A hard time limit.** CBS and A* both check the clock, so the solver returns within a few milliseconds of its budget. v2 stopped on a node count instead.
- **No rotation cycles.** Plans where robots move in a closed loop in one step (for example four robots circling a 2×2 block) count as conflicts, because a dependency-graph executor would deadlock on them. Following a robot into the cell it's leaving is still allowed.
- **True-distance heuristic** (a backward search from each goal), so A* isn't misled by walls.
- **Cardinal conflicts first** (Boyarski et al. 2015). CBS splits first on conflicts where every shortest path of both robots is affected, found with MDDs, then on semi-cardinal ones.
- **Target reasoning** (Li et al. 2020). When a robot passes through a cell where another robot is parked on its goal, CBS branches on "the parked robot arrives later" or "the other robot never enters that cell again", instead of pushing the conflict back one step at a time.
- **Tie-breaking** toward nodes with fewer conflicts.
- **Clear outcomes:** `solved`, `timeout`, `no_solution` (the search proved there is none), `unreachable`, or `invalid` (shared or blocked start or goal).

Each speed-up can be switched off (`solve(..., prioritize=False, targets=False, tiebreak=False)`). A test checks that all eight combinations give the same optimal plan cost.

## LaCAM and the fallback chain (M2a)

- **LaCAM** (Okumura, AAAI 2023), written for v3 from the papers, with PIBT (Okumura et al., AIJ 2022) generating moves. It's much faster than CBS and complete: given enough time it finds a plan if one exists, and it can prove there is none (it does for the corridor swap and the full 2×2 rotation). Its plans are valid but not the shortest.
- **Rotation-free by construction:** PIBT never proposes a move that closes a loop of robots, and every step is checked again before it's accepted.
- **Resumable:** a search can stop at a deadline and continue on the next call with the same result, as long as the map and robots haven't changed.
- **Fallback chain** (`planner.plan`): LaCAM for the first half of the budget, then CBS for the rest. If LaCAM found a plan, CBS tries to replace it with an optimal one; if not, CBS gets its turn anyway. `result.planner` says which one answered. (Part 1 ran CBS first; part 2 swapped the order, see below.)

## Benchmark

100 ms budget, on this laptop, in a single process. "Solved" counts only plans returned within the budget.
- **v2** ran with its node cap lifted and congestion off, so only the time budget limited it.
- **v3 basic** is v3 with the three speed-ups above switched off.

Random layouts from v2's map generator, 30 per row:

| Layouts | Robots | v2 | v3 basic | v3 |
|---|---|---|---|---|
| 22×16, 10% walls | 8 | 28/30 | 30/30 | 30/30 |
| 22×16, 20% walls | 8 | 19/30 | 28/30 | 29/30 |
| 22×16, 30% walls | 8 | 7/30 | 14/30 | 22/30 |
| tabletop 12×8, 10% walls | 6 | 29/30 | 30/30 | 30/30 |
| tabletop 12×8, 10% walls | 8 | 27/30 | 29/30 | 29/30 |
| tabletop 12×8, 20% walls | 6 | 22/30 | 24/30 | 28/30 |
| tabletop 12×8, 20% walls | 8 | 15/30 | 18/30 | 27/30 |
| **All** | | **147/210 (70%)** | **173/210 (82%)** | **195/210 (93%)** |

MovingAI maps, the first k robots of 10 "random" scenarios per row:

| Map | Robots | v2 | v3 basic | v3 |
|---|---|---|---|---|
| empty-16-16 | 8 | 10/10 | 10/10 | 10/10 |
| empty-16-16 | 16 | 4/10 | 6/10 | 9/10 |
| empty-16-16 | 24 | 0/10 | 0/10 | 7/10 |
| random-32-32-10 | 8 | 8/10 | 8/10 | 9/10 |
| random-32-32-10 | 16 | 2/10 | 5/10 | 8/10 |
| random-32-32-10 | 24 | 0/10 | 1/10 | 7/10 |
| random-32-32-20 | 8 | 9/10 | 10/10 | 10/10 |
| random-32-32-20 | 16 | 3/10 | 6/10 | 7/10 |
| room-32-32-4 | 8 | 8/10 | 8/10 | 9/10 |
| room-32-32-4 | 16 | 0/10 | 3/10 | 6/10 |
| **All** | | **44/100** | **57/100** | **82/100** |

- **Plan quality is unchanged.** Every layout v2 solved, v3 solved too, and the plan cost was identical on all of them.
- **The time limit holds.** v3 returned at most 5 ms past its budget, mostly 0–2 ms. v2's 95th-percentile time reached 196 ms on one row, because its A* can't be interrupted.
- **The speed-ups matter most on crowded maps.** For example, on the 12×8 tabletop with 20% walls and 8 robots, v3 solves 27 of 30, against 18 without the speed-ups.
- **Rotations are rare in practice.** None of v2's plans in these runs contained one. [tests/test_planner.py](../tests/test_planner.py) shows a case where plain CBS returns one and v3 rules it out.

### CBS vs LaCAM

Same layouts, 100 ms budget (`python scripts/benchmark.py --planners "v3,lacam,chain"`):

| Layouts | CBS | LaCAM | Chain (LaCAM, then CBS) |
|---|---|---|---|
| Random layouts (210) | 196 | 209 | 209 |
| MovingAI maps (100) | 82 | 100 | 100 |
| **All** | **278/310 (90%)** | **309/310 (100%)** | **309/310 (100%)** |

- LaCAM's 95th-percentile time was 26 ms or less on every row, and usually under 10 ms.
- **Plan cost:** LaCAM's plans cost 1–18% more than CBS's optimal plans, depending on the row (sum of arrival times, on layouts both solved).
- **The chain** solves everything LaCAM solves. On the 277 layouts CBS solved, it returned the optimal plan on 272 (98%); the misses are the most crowded MovingAI rows, where CBS ran out of time and the chain kept LaCAM's plan. When CBS can't finish, the chain uses about 90 ms of its 100: CBS stops 10 ms early, because it can run a few milliseconds past its own deadline.
- **Order changed in M2a part 2.** With CBS first (part 1), the chain solved 307/310, because LaCAM only got the second half of the budget. LaCAM-first also fixes a case the engine's random tests found: a robot parked in the only entrance to another's goal, which LaCAM can't solve in 20 s and CBS solves at once.
- **A known hard pattern for LaCAM:** goals in a dead end whose only way in passes over other robots' goals, so the robots must arrive deepest-goal-first. One random test layout (22×16, 20 robots) has this. CBS and LaCAM both fail on it, even with 10–20 s. Planning robots one at a time, farthest from their goal first, solves it immediately. LaCAM is complete, but its search is exhaustive, and in Python it explores only about 2,000 configurations per second.

Results near the 100 ms mark vary a little between runs. Run the script to reproduce them on your machine.
