# Engine and simulator

How plans are kept, replaced and carried out while the map changes and robots run at their own speeds. [Back to the overview](../README.md).

## The replanning engine (M2a)

Code: [engine/](../engine/).

- **One step per `tick()`,** on a simulated clock. Events between ticks: `add_walls`, `remove_walls`, `set_goal` and `delay` (a robot stalls for some steps).
- **Plan stability.** A plan that is still valid on the new map is kept. After a wall is removed, the engine replans only if the robots' remaining steps could drop by at least 3, and switches only if they really do.
- **Temporary goals.** A robot whose goal is walled off gets the nearest reachable cell with at least 3 open sides that also doesn't cut the map in two (an articulation point, such as the only way out of a dead end), so a parked robot can't seal others in. It is picked again after every map change, and the robot gets its real goal back as soon as that is reachable.
- **Holds.** With no plan yet, robots hold, and LaCAM's paused search continues on the next tick. A stalled robot holds, and so does every robot about to move into its cell.
- **Every plan and every step is validated** by [engine/validate.py](../engine/validate.py), which shares no code with the planners: same cell, swaps, rotation loops, jumps, blocked cells, wrong starts or goals. A plan that fails is rejected and robots hold. A step that fails is not executed.
- **Record and replay.** Every run keeps its start state, its events with their ticks, and every planner result. `Engine.replay()` rebuilds it exactly, with the planner or with the recorded results (so even a run planned against the wall clock replays step for step).
- **Tests** ([tests/test_engine.py](../tests/test_engine.py)). Every executed step is checked again with [tests/checks.py](../tests/checks.py).
  - 1,000 random sequences from Hypothesis: walls added and removed, goals moved, robots stalled. After the events stop, every robot must reach its goal or temporary goal, unless the planner proved there's no solution. The one other exception is a "hard layout": robots have waited 20 ticks for a plan and CBS with the same node budget can't solve the state either. Robots then wait safely, which is the right behaviour, but those may be at most 1% of the sequences; if CBS can solve the state, the test fails.
  - Six deliberately broken planners (jumps, collisions, swaps, wrong starts, missing robots, moves through walls) are always rejected. With plan validation switched off, the step check still stops a 2×2 rotation.
  - A run with CBS given no time completes through LaCAM alone.
  - The random tests found two real bugs while this was built. Planned waits weren't counted as steps, so a robot with a wait in its plan never moved again. And the chain gave CBS no turn while LaCAM was still searching.
- **Debug viewer:** `python scripts/view_record.py run.json` replays a record in a pygame window (`--png folder/` writes one image per tick instead).

## Timing, the executor and the planner process (M2b)

Code: [engine/live.py](../engine/live.py).

- **Robots run at their own speeds.** `LiveEngine` gives each robot a number of ticks per move, and `delay()` stalls it. A moving robot occupies both cells until it arrives.
- **Action Dependency Graph executor** (Hönig et al. 2019, [engine/executor.py](../engine/executor.py)). A robot starts a move only once every robot that leaves that cell earlier in the plan has left it. Robots running early or late keep the plan's order without replanning: in the tests, mixed speeds and stalls never caused a single replan.
- **Per-move shield.** Before each move the executor checks the next cell against the current map and the other robots, independently of the plan.
- **Commit cut.** A replan starts at the first step no robot has begun yet, plus `horizon` steps for planning time. Robots keep moving up to that step while the planner works. The new plan continues the old one from there, so no robot jumps, reverses or changes target mid-move. If a wall lands on a committed move, robots finish their current moves, stop, and the new plan starts from where they are.
- **Planner process** ([engine/worker.py](../engine/worker.py)). `PlannerWorker` runs the planner in its own process, one job at a time, with an explicit start method ("spawn"), so it behaves the same on Linux, WSL2, macOS and Windows. A result is used only if it's still valid for the current map and goals. If the worker overruns twice its budget or dies, it's restarted and robots wait at the cut. The worker keeps LaCAM's paused search between jobs.
- **Watchdog.** If no robot can move for 60 ticks while a plan is in force, the engine replans. The tests require that it never trips.
- **Tests** ([tests/test_live.py](../tests/test_live.py)). After every tick: no shared cells (moving robots count in both), no blocked cells, and robots only ever arrive where they were heading.
  - M2a's 1,000 random event sequences, now with speeds of 1–3 ticks per move, stalls of up to 6 ticks and cut horizons of 0–2.
  - Broken planners, broken validation (a 2×2 rotation never moves), LaCAM alone, replay, the worker giving the same plan as in-process, and a killed worker being restarted.
  - With the dependency check removed, 10 tests fail. With the shield removed, all still pass: the ordering alone keeps runs safe. With both removed, 29 fail.

## The simulator (M3)

Code: [sim/](../sim/), [scripts/simulator.py](../scripts/simulator.py).

![Robots rerouting around a person and a wall drawn while they move](v3-sim.gif)

- **A pygame window** in v2's floor-plan look, with a legend, a status bar (state, planner, plan version, last replan time, conflicts resolved, step) and a side panel listing each robot's status and recent events.
- **Edit the map while robots move.** Left-drag draws walls, right-drag erases them, and dragging a robot or a goal moves it. A robot that is mid-move is put down when it finishes that move.
- **A scripted person** (press `P`) walks back and forth across the floor. Robots never enter the cells the person is in or stepping into, and plan around where the person is heading ([moving obstacles](#moving-obstacles-m5b); `F` switches back to only where they are now). The person walks around parked robots and waits for moving ones. It stands in for camera-tracked people.
- **Smooth motion.** The engine ticks 10 times a second and robots are drawn between cells. The planner runs in its own process, so the window keeps drawing while it plans.
- **Frame times** with the planner busy: 3.3 ms median, 4.5 ms p95 and 17 ms worst over the test run (one frame over 16.7 ms). With the planner in the same process, the worst frame was 237 ms, which is why the window uses the worker. After start-up the main loop freezes long-lived memory (`gc.freeze()`), so a full garbage collection doesn't stall a frame.
- **Tests** ([tests/test_sim.py](../tests/test_sim.py)) drive the app headless: drawing, erasing, dragging robots and goals, the person, pause, restart, and the frame-time check above. After every step, no robot is on a wall or the person's cells, no two robots share a cell, and robots only move to a neighbouring cell or where the user put them.
- The M2b random tests now also move the person around and pick robots up and put them down.
- **The README GIF** is recorded by [scripts/record_sim.py](../scripts/record_sim.py), a scripted run of the real app (needs ffmpeg).

So far the window has only been run headless (in the tests and for the GIF), not checked on a real display.

**Known limit found while testing:** Hypothesis found a 6×8 layout with 8 robots that has a solution, but one robot must leave a one-cell-wide corridor and come back after two others are in. Neither planner finds that plan within a minute, so the robots hold safely and wait. A test keeps that layout so the behaviour can't change unnoticed. Layouts like this turn up in about 1 of 1,000 random sequences, and which ones Hypothesis generates depends on how the tests are invoked, so the random tests used to pass or fail by luck. They now allow such layouts (see M2a's tests above). Finding such plans needs a faster LaCAM (a compiled version) or a planner that reasons about corridors; neither is planned yet.

## Switchable replanning

Two engine features change how a reroute happens. Both can be chosen at start (`--cut`, `--no-eager`, `--horizon`) and switched while running (K and E, in the live window and the simulator):

- **Commit cut** (`--cut per-robot|shared`). *Shared*, the M2b behaviour, picks one cut step for all robots. When a robot's committed steps cross the new obstacle, every robot first finishes its current move and stops. *Per-robot* (closer to Hönig et al. 2019) gives each robot its own cut. A robot commits up to `--horizon` moves of its route, stopping short of any newly blocked cell. Commits are then cut back until no committed move waits on one that isn't, which keeps the joined plan deadlock-free. Robots the change doesn't touch keep moving while the planner works.
- **Eager planning** (`--no-eager` turns it off). The engine also plans between ticks: a map change is sent to the planner the frame it arrives, and a result is used the frame it lands, instead of waiting for the next 10 Hz tick each time. Robots still only move on ticks. These calls are recorded, so replays stay exact.

Measured live on the virtual table with [scripts/measure_reroute.py](../scripts/measure_reroute.py): 4 robots, a 60 ms camera delay, a box dropped onto a route every 2.5 s, 45 s per mode, 13–21 reroutes each (single runs, so the tails are rough):

| Mode | Seen → new plan (median) | p95 | Waiting at a cut, per robot and minute | Goals per minute |
|---|---|---|---|---|
| Shared cut, ticks only (M2b) | 345 ms | 698 ms | 1.8 s | 59 |
| Shared cut, eager | 123 ms | 456 ms | 1.6 s | 60 |
| Per-robot cut, ticks only | 257 ms | 310 ms | 0.2 s | 64 |
| **Per-robot cut, eager** (default) | **116 ms** | **130 ms** | **0.0 s** | **59** |

The default's worst cases are what improved most: 95 % of reroutes take 130 ms or less, most of which is the camera's delay and perception. Goals per minute don't differ beyond chance in runs this short.

The engine's own default stays *shared, ticks only*, as the reference behaviour; the live window and the simulator start in *per-robot, eager*. The random-sequence tests draw the cut mode at random and also switch it and call the between-tick planning mid-run, so every combination is checked against the same rules.

*Found while building this:* two real bugs, both fixed outright.

- **LaCAM ran past its budget.** It ran a breadth-first search from every goal twice before checking the clock: once to confirm goals are reachable and once for its distance tables. The one-shot `solve_lacam` also started its clock only after that set-up. With 60 robots it took up to 56 ms on a 20 ms budget, and a timing test failed. The tables are now computed once, the search is faster, and the clock starts first: LaCAM now answers within 2 ms of its budget. CBS shares the same tables. The live system's fallback chain always started its clock first, so it wasn't affected.
- **A moving robot's step.** For a robot in the middle of a move, the engine took the move's start step from `progress`. When the plan waits before that move, that is too early, so a cut could place the robot a few steps behind where it was. It now uses the step the move ends on. The shared cut had the same flaw. With a delayed planner, as in the live window, it failed 1 run in 180 on the replan test layouts, and 0 after the fix.

## Moving obstacles (M5b)

Done in the simulator; on the camera path it works, but is not yet a clear win. Code: [world/tracks.py](../world/tracks.py), [engine/live.py](../engine/live.py). Until now a person was just cells that turn blocked and free again, so plans changed with nearly every step they took. Now robots plan around where the person is heading. `F` switches it in both windows.

- **Tracking.** The tracker gets only occupied cells, as a camera would give, never the person's script. A Kalman filter with constant velocity follows each object. Something counts as moving once it has travelled a full cell, and stops counting 0.7 s after it stands still. Everything else stays an ordinary obstacle.
- **Forecast.** The object's shape is moved along its velocity for 1.5 s, widening a little with uncertainty, and stopping at walls and the table's edge. One second ahead, it covered 81–92 % of the cells the scripted person really took on an open floor, and 37–81 % with walls to walk around, where nobody can tell which way they'll turn (lowest for a fast person).
- **Planning.** Each robot gets a list of (cell, step) pairs to stay out of, worked out from its own speed. CBS and LaCAM both respect them.
- **Giving way.** The executor normally drops waits from a plan, because only the order of moves matters. It keeps one while leaving early would meet the forecast. A robot also doesn't start into a cell the person is expected to take before the move would be over. A plan stands if giving way for up to 2 s in all is enough.
- **Safety doesn't depend on the forecast.** The shield checks where the person is *seen now*, whatever was predicted. The random-sequence tests also feed in forecasts that are plain wrong, and check that no robot ever starts a move into the obstacle. If no plan fits a forecast, its cells count as blocked for a second, as before.
- **From the camera,** a moving hand is a mix of UNKNOWN (its edges, where the image changes) and BLOCKED (its middle, where it doesn't), and cells flicker between the two. The map sync now treats it as one moving thing, while a box that has stood for a second stays a wall even when a hand passes over it. The tracker measured 1.1, 2.3 and 4.0 cells/s for hands moving at 1, 2 and 4.

*In the simulator* (100 layouts, 8 robots with one goal each, plans arriving 0.1 s after they are asked for; [scripts/measure_crossings.py](../scripts/measure_crossings.py)), off → on, per run:

| Person's pace | Replans | Ticks the person waited for a robot | Robots standing still (robot-ticks) | Until all arrive |
|---|---|---|---|---|
| fast (0.3 s per cell) | 5.05 → 2.38 | 1.07 → 0.25 | 27.6 → 32.0 | 83.1 → 79.5 |
| walking (0.5 s) | 3.12 → 1.27 | 0.40 → 0.07 | 27.8 → 32.8 | 80.4 → 79.6 |
| slow (0.9 s) | 1.49 → 1.72 | 0.21 → 0.14 | 27.0 → 31.6 | 78.2 → 79.0 |

- Fewer than half the replans at a normal or fast pace, and robots are in the person's way far less. Robots pause about 15–20 % more, because they wait instead of rerouting, but finish no later. For a slow walker it isn't worth much.
- The shield never had to stop a robot in either mode, and no moving robot came closer than one cell, centre to centre. `--margin 1` keeps robots a cell further away.

*On the virtual table* (a hand sweeping to and fro, 14 s, 12 layouts; [scripts/measure_hand.py](../scripts/measure_hand.py)), off → on:

| Hand speed | Replans | Time under the hand (robot-frames) | Stopped (robot-ticks) |
|---|---|---|---|
| 1 cell/s | 26.3 → 34.1 | 68 → 42 | 47 → 51 |
| 2 cells/s | 41.2 → 39.4 | 120 → 109 | 40 → 51 |
| 4 cells/s | 55.2 → 44.6 | 173 → 161 | 42 → 55 |

- Robots end up under the hand less, but stop more. The hand covers half the height of this small table, so there is often no good way round. That's a mixed result, so the live window starts with prediction **off** (`--predict` or `F` turns it on). Real footage should decide it.

*Found while building this,* three bugs, fixed outright:

- **Plans could be starved.** Every map change threw away the plan being computed. When changes came faster than plans, hardly any plan was ever used. A plan under way is now finished, and checked against the latest map when it arrives.
- **The per-robot cut could leave robots behind.** Joining plans padded robots that were behind with waits, and the commit horizon counted those waits as steps. Under constant replanning, some robots committed only to waiting. The committed moves are now re-timed when plans are joined, and the horizon counts moves. With a fast person and a planner that takes 0.2 s, robots had been reaching 4 goals a minute; now they reach about 80.
- **The scripted person** stopped for good after one crossing instead of walking back.
