# v3: live replanning

Robots keep moving and replan while the map changes. The map comes from mouse clicks in a simulator, or from a camera above a table. The full plan is in [PLAN.md](PLAN.md), and the research reviews behind it are in [REVIEW.md](REVIEW.md).

| | What it does | State |
|---|---|---|
| **Planning** (M1, M2a) | CBS and LaCAM with a hard time limit | done |
| **Moving** (M2b, M3) | Robots at different speeds, replanning mid-move; a simulator to play with | done |
| **Seeing** (M4, M5) | A camera picture becomes the map; robots reroute around what it shows | done on a rendered table, **no real camera yet** |
| **Moving obstacles** (M5b) | Plans around where a person is heading | done in the simulator, mixed on the camera path |
| **Learning** (M7, M8) | A model that tells shadows from objects and improves itself in use | done on rendered frames, **no real footage yet** |
| **Real robots** (M6) | Signed radio messages, and safe stops when anything fails | done against simulated robots, **no hardware yet** |

Try it first: `python scripts/simulator.py --person` and `python scripts/live.py --virtual --realism phone` (see [Run](#run)).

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
- **Fallback chain** (`planner.plan`): LaCAM for the first half of the budget, then CBS for the rest. If LaCAM found a plan, CBS tries to replace it with an optimal one; if not, CBS gets its turn anyway. `result.planner` says which one answered. (Part 1 ran CBS first; part 2 swapped the order, see below.)

**M2a, part 2 is done:** the replanning engine ([engine/](engine/)).

- **One step per `tick()`,** on a simulated clock. Events between ticks: `add_walls`, `remove_walls`, `set_goal` and `delay` (a robot stalls for some steps).
- **Plan stability.** A plan that is still valid on the new map is kept. After a wall is removed, the engine replans only if the robots' remaining steps could drop by at least 3, and switches only if they really do.
- **Temporary goals.** A robot whose goal is walled off gets the nearest reachable cell with at least 3 open sides that also doesn't cut the map in two (an articulation point, such as the only way out of a dead end), so a parked robot can't seal others in. It is picked again after every map change, and the robot gets its real goal back as soon as that is reachable.
- **Holds.** With no plan yet, robots hold, and LaCAM's paused search continues on the next tick. A stalled robot holds, and so does every robot about to move into its cell.
- **Every plan and every step is validated** by [engine/validate.py](engine/validate.py), which shares no code with the planners: same cell, swaps, rotation loops, jumps, blocked cells, wrong starts or goals. A plan that fails is rejected and robots hold. A step that fails is not executed.
- **Record and replay.** Every run keeps its start state, its events with their ticks, and every planner result. `Engine.replay()` rebuilds it exactly, with the planner or with the recorded results (so even a run planned against the wall clock replays step for step).
- **Tests** ([tests/test_engine.py](tests/test_engine.py)). Every executed step is checked again with [tests/checks.py](tests/checks.py).
  - 1,000 random sequences from Hypothesis: walls added and removed, goals moved, robots stalled. After the events stop, every robot must reach its goal or temporary goal, unless the planner proved there's no solution. The one other exception is a "hard layout": robots have waited 20 ticks for a plan and CBS with the same node budget can't solve the state either. Robots then wait safely, which is the right behaviour, but those may be at most 1% of the sequences; if CBS can solve the state, the test fails.
  - Six deliberately broken planners (jumps, collisions, swaps, wrong starts, missing robots, moves through walls) are always rejected. With plan validation switched off, the step check still stops a 2×2 rotation.
  - A run with CBS given no time completes through LaCAM alone.
  - The random tests found two real bugs while this was built. Planned waits weren't counted as steps, so a robot with a wait in its plan never moved again. And the chain gave CBS no turn while LaCAM was still searching.
- **Debug viewer:** `python scripts/view_record.py run.json` replays a record in a pygame window (`--png folder/` writes one image per tick instead).

**M2b is done:** timing, the executor and the planner process ([engine/live.py](engine/live.py)).

- **Robots run at their own speeds.** `LiveEngine` gives each robot a number of ticks per move, and `delay()` stalls it. A moving robot occupies both cells until it arrives.
- **Action Dependency Graph executor** (Hönig et al. 2019, [engine/executor.py](engine/executor.py)). A robot starts a move only once every robot that leaves that cell earlier in the plan has left it. Robots running early or late keep the plan's order without replanning: in the tests, mixed speeds and stalls never caused a single replan.
- **Per-move shield.** Before each move the executor checks the next cell against the current map and the other robots, independently of the plan.
- **Commit cut.** A replan starts at the first step no robot has begun yet, plus `horizon` steps for planning time. Robots keep moving up to that step while the planner works. The new plan continues the old one from there, so no robot jumps, reverses or changes target mid-move. If a wall lands on a committed move, robots finish their current moves, stop, and the new plan starts from where they are.
- **Planner process** ([engine/worker.py](engine/worker.py)). `PlannerWorker` runs the planner in its own process, one job at a time, with an explicit start method ("spawn"), so it behaves the same on Linux, WSL2, macOS and Windows. A result is used only if it's still valid for the current map and goals. If the worker overruns twice its budget or dies, it's restarted and robots wait at the cut. The worker keeps LaCAM's paused search between jobs.
- **Watchdog.** If no robot can move for 60 ticks while a plan is in force, the engine replans. The tests require that it never trips.
- **Tests** ([tests/test_live.py](tests/test_live.py)). After every tick: no shared cells (moving robots count in both), no blocked cells, and robots only ever arrive where they were heading.
  - M2a's 1,000 random event sequences, now with speeds of 1–3 ticks per move, stalls of up to 6 ticks and cut horizons of 0–2.
  - Broken planners, broken validation (a 2×2 rotation never moves), LaCAM alone, replay, the worker giving the same plan as in-process, and a killed worker being restarted.
  - With the dependency check removed, 10 tests fail. With the shield removed, all still pass: the ordering alone keeps runs safe. With both removed, 29 fail.

**M3 is done:** the simulator ([sim/](sim/), [scripts/simulator.py](scripts/simulator.py)).

![Robots rerouting around a person and a wall drawn while they move](docs/v3-sim.gif)

- **A pygame window** in v2's floor-plan look, with a legend, a status bar (state, planner, plan version, last replan time, conflicts resolved, step) and a side panel listing each robot's status and recent events.
- **Edit the map while robots move.** Left-drag draws walls, right-drag erases them, and dragging a robot or a goal moves it. A robot that is mid-move is put down when it finishes that move.
- **A scripted person** (press `P`) walks back and forth across the floor. Robots never enter the cells the person is in or stepping into, and plan around where the person is heading (M5b below; `F` switches back to only where they are now). The person walks around parked robots and waits for moving ones. It stands in for camera-tracked people.
- **Smooth motion.** The engine ticks 10 times a second and robots are drawn between cells. The planner runs in its own process, so the window keeps drawing while it plans.
- **Frame times** with the planner busy: 3.3 ms median, 4.5 ms p95 and 17 ms worst over the test run (one frame over 16.7 ms). With the planner in the same process, the worst frame was 237 ms, which is why the window uses the worker. After start-up the main loop freezes long-lived memory (`gc.freeze()`), so a full garbage collection doesn't stall a frame.
- **Tests** ([tests/test_sim.py](tests/test_sim.py)) drive the app headless: drawing, erasing, dragging robots and goals, the person, pause, restart, and the frame-time check above. After every step, no robot is on a wall or the person's cells, no two robots share a cell, and robots only move to a neighbouring cell or where the user put them.
- The M2b random tests now also move the person around and pick robots up and put them down.
- **The README GIF** is recorded by [scripts/record_sim.py](scripts/record_sim.py), a scripted run of the real app (needs ffmpeg).

So far the window has only been run headless (in the tests and for the GIF), not checked on a real display.

**Known limit found while testing:** Hypothesis found a 6×8 layout with 8 robots that has a solution, but one robot must leave a one-cell-wide corridor and come back after two others are in. Neither planner finds that plan within a minute, so the robots hold safely and wait. A test keeps that layout so the behaviour can't change unnoticed. Layouts like this turn up in about 1 of 1,000 random sequences, and which ones Hypothesis generates depends on how the tests are invoked, so the random tests used to pass or fail by luck. They now allow such layouts (see M2a's tests above). Finding such plans needs a faster LaCAM (a compiled version) or a planner that reasons about corridors; neither is planned yet.

**M4 is done:** calibration, perception and recorded-video replay ([perception/](perception/), [sources/](sources/), [world/](world/)).

![The camera view with detected obstacles, and three virtual robots replanning around them](docs/v3-perception.gif)

There is no camera yet, so everything here is tested on rendered frames. A small ray-caster ([perception/synth.py](perception/synth.py)) renders the tabletop through a realistic lens (a tilted, off-centre camera with barrel distortion), with sensor noise and lighting drift, so the truth is known exactly. That is a test bench, not a claim about real footage: real clips replace it as regression tests in M5.

- **Lens calibration** with a printed ChArUco board ([perception/calibrate.py](perception/calibrate.py)). In the tests, the recovered lens model puts points on the table within 2 mm of where they really are.
- **Table pose** from the four corner markers, using every marker corner with RANSAC, so one misread marker is outvoted. Three of the four markers are enough. The pose stays locked while it moves less than a pixel, so noise doesn't shake the map, and a camera that really moved is followed after 3 frames.
- **Top-down view** of the grid in one remap, lens distortion included.
- **Obstacles** are found by comparing with a photo of the empty table, not by adaptive background subtraction, which slowly learns a box that stays put. Overall brightness is normalised first, so slow lighting drift doesn't read as obstacles. Any sliver of change blocks a cell: a 22 mm box over a grid corner blocks all four cells. The reference is only refreshed after checking the table is still empty apart from lighting.
- **Robots** carry an ArUco marker on top. Their position is found where the marker's ray meets the plane at the robot's height (parallax correction): within 2 mm in the tests, against more than 15 mm of error near the edge of the view without the correction. Robots are masked out, so they never count as obstacles.
- **Not knowing is a state.** Cells where something is moving (a hand) are UNKNOWN, not BLOCKED. Every cell starts UNKNOWN, blocks after 2 frames and frees after 10 (about 70 ms and 330 ms at 30 fps): a missed obstacle can cause a collision, a false one only a detour. A robot whose marker disappears makes the cells around it UNKNOWN, and if fewer than three corner markers are visible, the whole snapshot is unhealthy.
- **Into the engine** ([world/sync.py](world/sync.py)). BLOCKED cells become walls, UNKNOWN cells temporary obstacles, robots the camera sees become obstacles for the engine's virtual robots, and a robot whose cell turns BLOCKED or UNKNOWN stops. An unhealthy snapshot, or none for 0.5 s, stops every robot.
- **Obstacle inflation** is computed from robot size, speed and latency (`inflation_cells`), but switched off by default: the right value depends on the real robots and the measured camera latency, so it is set in M5.
- **Latency,** replaying the rendered session at 1280×720 on this laptop ([scripts/replay.py](scripts/replay.py)): perception takes 18.5 ms per frame (median; 21 ms p95), and an engine tick with planning 0.1 ms (3 robots on 12×8). A box put down by hand is BLOCKED 230–300 ms later; most of that is waiting for the hand to clear, then 3 frames of UNKNOWN and 2 to block. The camera's own exposure and transfer time can't be measured without a camera.
- **Session logging** ([perception/logger.py](perception/logger.py), [scripts/record_session.py](scripts/record_session.py)): frames, timestamps and metadata (lighting, camera settings, which calibration), ready for replay now and as training data for M7. Sessions go to `data/`, which git ignores. Not yet run against a real camera.
- **Floor plans:** `python scripts/simulator.py --map plan.png` turns dark pixels into walls. Images are size-checked before they are decoded.
- **Tests:**
  - [tests/test_perception.py](tests/test_perception.py) runs a scripted session frame by frame: robots put down, a box placed by hand, lighting dimming by 15 %, a hand hiding a robot, a tall box placed, the first box taken away, and two corner markers covered. It checks that no cell under a box is ever reported free, no empty cell is reported blocked, robots are within 3 mm, a hidden robot's cell is UNKNOWN and the pose loss is reported. It runs again after a round trip through a compressed (MJPG) video file, where about 2 % of marker detections drop; those frames must still be safe.
  - An end-to-end test drives three virtual robots from the same frames. They must never start a move into a cell the camera reports BLOCKED or UNKNOWN, must stop while the pose is lost, and must arrive. With the sync changed to ignore UNKNOWN cells, the test fails.
  - [tests/test_world_sync.py](tests/test_world_sync.py) and [tests/test_rig_tools.py](tests/test_rig_tools.py) cover the sync rules, logging, floor plans and the calibration tool from printed board to reference photo.

**Known limits of the classical pipeline:**
- An obstacle must differ in colour from the table. A box close to the table's colour can be missed; that is part of what M7's learned model is for.
- Shadows, uneven light, blur and compression: see *Realistic virtual table* below, which measures them and adds switchable options for each.
- Tall objects also block cells just behind them as seen from the camera. That's on the safe side.

**M5's software is done; its real-camera checks are still open** ([live/](live/), [sources/camera.py](sources/camera.py), [scripts/live.py](scripts/live.py)). No camera has been connected yet, so everything below runs against a *virtual table*: the rendered rig from M4, running live, where boxes, a hand and covered markers are added by mouse or by a test.

- **Camera source** ([sources/camera.py](sources/camera.py)). A capture thread keeps only the newest frame, stamped with the time it arrived, so perception never works through a queue of old frames. It asks the driver to switch off automatic exposure, white balance and focus, and reports what the driver accepted. A camera that stops sending frames is reopened.
- **Virtual table** ([sources/virtual.py](sources/virtual.py)): the same interface, rendering about 30 frames a second, with an optional delay to stand in for a camera's exposure and transfer time.
- **The live loop** ([live/app.py](live/app.py)). A perception thread turns the newest frame into a snapshot. The main loop applies it, ticks the engine 10 times a second with the planner in its own process, and gives robots new goals when they arrive. It measures how long each reroute takes, from the capture of the frame that showed a new obstacle to the new plan taking effect.
- **The window** (`python scripts/live.py --virtual`, or `--device 0 --camera camera.json` with a camera) looks like the GIF above, with live status: camera frame rate, frame age, perception time and the last reroute time. B takes the reference photo, and goals can be dragged on the map. On the virtual table, a click puts a box down, holding H moves a hand, C covers two corner markers and L dims the light.
- **Measured on the virtual table** (4 robots, 3–5 ticks per cell, a 60 ms simulated camera delay, a box dropped onto a route every 2.5 s for a minute): perception took 18 ms per frame (median), and frames were 98 ms old when used (median). Reroute times per mode are in *Switchable replanning* below.
- **Camera latency tool** ([scripts/measure_latency.py](scripts/measure_latency.py)). It flips a patch on screen between black and white and times how long the camera takes to show each flip. That covers the part of the loop rendered frames can't: exposure, transfer and the driver. It's tested on synthetic data only.
- **Tests** ([tests/test_live_app.py](tests/test_live_app.py), [tests/test_camera.py](tests/test_camera.py)) step the loop frame by frame on the virtual table:
  - Cells start UNKNOWN, and robots wait until the table has been seen.
  - A box dropped on a route makes the robots avoid it within 0.5 s; once the box is seen, the new plan follows within one engine tick plus one frame. Taking the box away frees the cell again.
  - A hand hovering ahead of a robot makes those cells UNKNOWN; that robot holds, and a robot elsewhere carries on.
  - Covering one corner marker changes nothing (three are enough). Covering two stops every robot until they are uncovered.
  - A camera that goes quiet for longer than 0.5 s stops every robot.
  - The window runs headless on the virtual table, and the camera source keeps only the newest frame and reconnects after a failure.

**Realistic virtual table.** The M4 renderer drew a clean, evenly lit table. Real footage won't be, so the renderer now has six effects, each switchable ([perception/synth.py](perception/synth.py), `Realism`):

- **shadows**: boxes, hands and robots cast soft shadows onto the table, away from a light at a set direction and height
- **uneven**: a bright patch, as from a lamp or window to one side
- **drift**: that patch moves slowly, as daylight does
- **flicker**: exposure varies a little from frame to frame
- **blur**: slight defocus
- **jpeg**: compression, as in a phone's Wi-Fi stream

There are also presets (`off`, `indoor`, `phone`, `harsh`) and three box colours: cardboard, grey, and a pale grey close to the table itself. With every effect off, frames are identical to before, so the M4 tests are unchanged.

Measured against these, the M4 pipeline had four weak spots. Each now has a perception option ([perception/pipeline.py](perception/pipeline.py), `DetectParams`), off by default there so M4 stays the reference:

- **`lighting="local"`**: brightness is corrected per 64 px block (median over pixels that still match the table's colour) instead of once for the whole frame, so a moving bright patch no longer reads as obstacles.
- **`robot_shadows`**: the direction and length of robots' shadows are found by fitting the shadow's shape around all robots at once, and that area is masked along with the robot. No light direction is configured. Box shadows are left alone on purpose: a grey box and a shadow look alike, and missing a box is the worse error.
- **`edges`**: a cell with new edges (not in the reference photo) counts as occupied. That finds boxes close to the table's colour by their outline.
- **`marker_retry`**: a marker (robot or corner) that was just lost is looked for again around where it was, enlarged 2× with a finer detector.

![The same rendered frame under a drifting light: the M4 pipeline blocks 52 of 92 empty cells, the pipeline with the four options blocks 2](docs/v3-realism.png)

*One frame of the scripted session, with the light drifting across the table. Left, the M4 pipeline reads the brighter side as obstacles: 52 of 92 empty cells blocked. Right, with the options on: 2, both next to the box. Rendered with [scripts/record_realism_still.py](scripts/record_realism_still.py).*

The live window turns all four on. Results on the scripted 190-frame session, counted in cell-frames (one cell wrong in one frame), M4 pipeline → all four options:

| Effect | Pale boxes missed | False blocks (cardboard) | Robot markers dropped | ms per frame |
|---|---|---|---|---|
| none | 292 → 0 | 0 → 159 | 0 → 0 % | 19 → 27 |
| shadows | 220 → 0 | 1408 → 756 | 0 → 0 % | |
| uneven | 292 → 0 | 0 → 159 | 0 → 0 % | |
| drift | 244 → 0 | 3313 → 159 | 0 → 0 % | |
| flicker | 292 → 0 | 0 → 159 | 0 → 0 % | |
| blur | 292 → 0 | 118 → 161 | 58 → 24 % | |
| jpeg | 292 → 0 | 0 → 159 | 9 → 0 % | |
| phone preset | 220 → 0 | 1072 → 932 | 68 → 7 % | |
| harsh preset | 133 → 0 | 3266 → 1966 | 67 → 47 % | |

- **Cardboard and grey boxes are never missed**, under any effect, with either setting. With the options on, pale boxes aren't missed either.
- **The cost is false blocks and time.** On a clean image, the edge option adds about one false cell per frame: 145 of the 159 are next to a box, where an edge on a cell line counts for both cells. Under blur they add some too. That's the safe direction: a detour, not a collision. Perception takes about 8 ms more per frame.
- **Box shadows stay the main source of false blocks** (shadows, phone, harsh), and the harsh preset still loses almost half of the robot markers. Telling a shadow from a dark object is what M7's learned model is for (below).
- **Robots whose marker is lost before it was ever seen** read as obstacles (BLOCKED), which is just as safe as UNKNOWN. A test checks that a robot without a visible marker is never on a FREE cell.

`python scripts/realism_report.py` prints the full table (every effect × box colour × setting). In the live window, `--realism phone` starts with a preset, 1–6 switch the effects, O changes the colour of boxes put down next, 7–0 and M switch the perception options and `--perception reference` starts with the M4 pipeline. [tests/test_realism.py](tests/test_realism.py) checks each effect and that each option fixes what it targets without missing an obstacle.

*Found while building this:* a real bug in the table pose, fixed outright. RANSAC's final pose comes from a minimal sample, so with exactly three corner markers visible, one good corner could land just outside its 3 px threshold, and the tracker, which needed all 12 corners as inliers, reported the pose lost. Every robot stopped for no reason. It showed under the phone preset while a hand covered the fourth marker, with every corner within 1.3 px of the truth. The pose is now refined first, and inliers are decided again against the refined pose.

**M7a is done on rendered data: learned perception** ([learn/](learn/)). A small model answers one question for every 10 mm of the table: is this floor? It is trained on frames from the virtual table, which come with exact labels. It hasn't seen real footage yet.

- **The model** ([learn/model.py](learn/model.py)): five small neural networks that vote, written in numpy. It trains in about 30 s on a laptop CPU and is 150 KB. It looks at how each tile differs from the empty-table photo in brightness, colour and *pattern*: a shadow dims the table's printed lines, an object hides them.
- **Combination rule** ([learn/combine.py](learn/combine.py)). A cell is occupied if either the classical pipeline or the model says so, and UNKNOWN if the model suspects something. The model may overrule a classical "occupied" only if all five networks are sure about every tile, the cell passes the empty-table check, no robot has just lost its marker beside it, and the cell isn't being freed right beside a robot. The time filter then still wants 10 such frames in a row.
- **Empty-table check** ([learn/anomaly.py](learn/anomaly.py)): learns what this table normally looks like when the reference photo is taken, shadows included, without any labels. It can only veto.
- **How sure is sure enough** is set on held-out sessions with conformal risk control: on tables like those, the expected share of occupied cells cleared is at most 2 %.

Single frames, on 135 sealed sessions that neither training nor tuning has seen (`python scripts/train_floor.py --report`):

| Scenes | Occupied cells missed, classical → with model | Empty cells blocked, classical → with model |
|---|---|---|
| **All** (95 % interval) | **4.72 %** (4.0–5.5) → **0.12 %** (0.05–0.19) | **7.0 %** (6.4–7.8) → **3.7 %** (3.2–4.1) |
| Boxes close to the table's colour | 13.5 % → 0.05 % | 8.5 % → 3.5 % |
| Grey boxes | 1.4 % → 0 % | 8.2 % → 2.8 % |
| Colours and sizes never trained on | 0 % → 0 % | 8.8 % → 4.1 % |
| Shadows | 4.1 % → 0.06 % | 7.2 % → 3.2 % |
| Phone stream | 5.1 % → 0.06 % | 8.6 % → 5.9 % |
| Harsh light | 3.8 % → 0.66 % | 9.6 % → 6.8 % |

Through the whole pipeline, on the scripted 190-frame session (`python scripts/realism_report.py --settings all model`), no obstacle was missed under any effect or box colour, with or without the model. False blocks with cardboard boxes went from 756 to 285 with shadows, from 932 to 578 with the phone preset and from 1966 to 1622 with the harsh one. The model adds about 9 ms per frame. `M` switches it in the live window.

**M8 is done on the virtual table: the model improves itself while the system is used** ([learn/improve.py](learn/improve.py)). The live window does this by default (`--no-improve` turns it off):

1. **Collect.** It saves the frames where the model overruled the classical view or wasn't sure, plus a few random ones.
2. **Label**, with evidence the model had no part in ([learn/collect.py](learn/collect.py)). Learning from its own answers would only make it surer of its mistakes. On the virtual table the renderer knows the truth. With a real camera, accepted evidence is: a person's middle click ("the map is wrong here"), a new empty-table photo, table a real robot has just driven off, and colours no shadow could cause.
3. **Retrain** after 60 new cases, in a low-priority background process, on the starting data plus every case so far. The new model is tuned to miss no more than the live one.
4. **Gate** ([learn/gate.py](learn/gate.py)). On freshly rendered test sessions it must be significantly better at something and not worse on any kind of scene, and the scripted sessions must be flawless.
5. **Trial.** It watches along for 300 frames without having a say, and fails if it keeps clearing a cell that holds an object.
6. **Live,** automatically. It is watched for another 900 frames and taken back at once if it fails the same check.

`python scripts/improve_demo.py` shows one full turn, starting from a model that has never seen a shadow or a phone-like stream. After two minutes of use (120 saved cases) it had replaced itself: on sealed sessions, false blocks went from 8.1 % to 7.0 %, and misses stayed the same within noise (0.09 % and 0.08 %). A deliberately damaged model was refused. While this was being built, the gate also turned away several candidates that traded a few more misses for fewer false blocks, as it should.

What none of this changes: the shield, the time filter and the combination rule work the same whichever model is live. What is still open: everything here is learned and tested on rendered frames, and on a real camera steps 2 to 4 need a test set labelled by a person.

**Still to do for M5,** with a camera: run the checks above on the real table and measure the real latency end to end. The scripts are ready: [scripts/calibrate.py](scripts/calibrate.py) for the rig, [scripts/measure_latency.py](scripts/measure_latency.py) for the camera, and [scripts/record_session.py](scripts/record_session.py) for the first real regression clips.

**M6 is done against simulated robots** ([robots/](robots/)). No robots have been bought yet. Everything around them is built, and only the hardware is made up: the simulated robots run at uneven speeds, slip a little, and are reached over a radio that delays, loses and repeats messages.

![Simulated robots seen by the rendered camera, with failures along the way](docs/v3-robots.gif)

*Six simulated robots. A box lands on the table, the camera goes dark, the controller crashes and is replaced, and R5 can't be reached for a while. Left: the rendered camera. Right: what the engine plans on. Recorded with [scripts/robots_demo.py](scripts/robots_demo.py).*

- **A move ends when the camera says so** ([robots/fleet.py](robots/fleet.py)). The engine works as before, but a move is finished only when the robot reports it *and* its marker is seen in the new cell. Until then the robot keeps both cells, and nobody else enters them.
- **Robots hold,** mid-move if need be, while there is no fresh picture, while their marker can't be seen, or while something is in the cell they are entering. If it is still there after 1.5 s, the robot goes back to the cell it came from and gets a new plan.
- **Everything stops,** until someone resets it, when a robot is seen more than 25 mm off its line, when a robot reports an emergency stop, or when one is ordered.
- **The robot's own rules** ([robots/firmware.py](robots/firmware.py)) don't trust the controller: no heartbeat for 0.3 s and it stops, at most one cell per command, its own speed limit, and an emergency stop that only a reset clears.
- **Messages are signed** ([robots/protocol.py](robots/protocol.py)) with HMAC-SHA256 and a key per session. Forged, changed, repeated, late or recorded messages are dropped.
- **Tests** ([tests/test_robots.py](tests/test_robots.py)): 12 random layouts with 4 to 8 robots at 20 % message loss all arrive without touching. Then things are broken on purpose: the controller dies, a robot can't be reached, the camera goes dark or loses the table, a marker is hidden, a robot drives off course or jams, a box lands in front of one, an eavesdropper replays everything ever sent. Each ends in a safe stop, and the robots carry on once it is over. One test runs the whole chain on rendered frames with the learned model.

`python scripts/robots_demo.py` runs six robots through a series of these failures (`--video out.mp4` films it).

*Found while building this,* by the tests above:

- **A recorded greeting could end a robot's session.** An eavesdropper couldn't steer a robot, but could cut it off. A new session now replaces the old one only when the first message signed with its key arrives.
- **Two connection bugs** that only a lossy radio shows: a late answer crossing a repeated greeting left the two sides with different keys, and the reconnect timer was reset by normal traffic.
- **Robots were boxed in by their own shadows.** The estimate of where the light is was up to 27 mm off, so the edge of a robot's shadow blocked the cell beside it. It now fits the whole shadow shape and was within 5 mm in five different lights, with no cells blocked around the robots (up to 12 before).

**M5b is done in the simulator, and works but is not yet a clear win on the camera path:** moving obstacles ([world/tracks.py](world/tracks.py), [engine/live.py](engine/live.py)). Until now a person was just cells that turn blocked and free again, so plans changed with nearly every step they took. Now robots plan around where the person is heading. `F` switches it in both windows.

- **Tracking.** The tracker gets only occupied cells, as a camera would give, never the person's script. A Kalman filter with constant velocity follows each object. Something counts as moving once it has travelled a full cell, and stops counting 0.7 s after it stands still. Everything else stays an ordinary obstacle.
- **Forecast.** The object's shape is moved along its velocity for 1.5 s, widening a little with uncertainty, and stopping at walls and the table's edge. One second ahead, it covered 81–92 % of the cells the scripted person really took on an open floor, and 37–81 % with walls to walk around, where nobody can tell which way they'll turn (lowest for a fast person).
- **Planning.** Each robot gets a list of (cell, step) pairs to stay out of, worked out from its own speed. CBS and LaCAM both respect them.
- **Giving way.** The executor normally drops waits from a plan, because only the order of moves matters. It keeps one while leaving early would meet the forecast. A robot also doesn't start into a cell the person is expected to take before the move would be over. A plan stands if giving way for up to 2 s in all is enough.
- **Safety doesn't depend on the forecast.** The shield checks where the person is *seen now*, whatever was predicted. The random-sequence tests also feed in forecasts that are plain wrong, and check that no robot ever starts a move into the obstacle. If no plan fits a forecast, its cells count as blocked for a second, as before.
- **From the camera,** a moving hand is a mix of UNKNOWN (its edges, where the image changes) and BLOCKED (its middle, where it doesn't), and cells flicker between the two. The map sync now treats it as one moving thing, while a box that has stood for a second stays a wall even when a hand passes over it. The tracker measured 1.1, 2.3 and 4.0 cells/s for hands moving at 1, 2 and 4.

*In the simulator* (100 layouts, 8 robots with one goal each, plans arriving 0.1 s after they are asked for; [scripts/measure_crossings.py](scripts/measure_crossings.py)), off → on, per run:

| Person's pace | Replans | Ticks the person waited for a robot | Robots standing still (robot-ticks) | Until all arrive |
|---|---|---|---|---|
| fast (0.3 s per cell) | 5.05 → 2.38 | 1.07 → 0.25 | 27.6 → 32.0 | 83.1 → 79.5 |
| walking (0.5 s) | 3.12 → 1.27 | 0.40 → 0.07 | 27.8 → 32.8 | 80.4 → 79.6 |
| slow (0.9 s) | 1.49 → 1.72 | 0.21 → 0.14 | 27.0 → 31.6 | 78.2 → 79.0 |

- Fewer than half the replans at a normal or fast pace, and robots are in the person's way far less. Robots pause about 15–20 % more, because they wait instead of rerouting, but finish no later. For a slow walker it isn't worth much.
- The shield never had to stop a robot in either mode, and no moving robot came closer than one cell, centre to centre. `--margin 1` keeps robots a cell further away.

*On the virtual table* (a hand sweeping to and fro, 14 s, 12 layouts; [scripts/measure_hand.py](scripts/measure_hand.py)), off → on:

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

**Switchable replanning.** Two engine features change how a reroute happens. Both can be chosen at start (`--cut`, `--no-eager`, `--horizon`) and switched while running (K and E, in the live window and the simulator):

- **Commit cut** (`--cut per-robot|shared`). *Shared*, the M2b behaviour, picks one cut step for all robots. When a robot's committed steps cross the new obstacle, every robot first finishes its current move and stops. *Per-robot* (closer to Hönig et al. 2019) gives each robot its own cut. A robot commits up to `--horizon` moves of its route, stopping short of any newly blocked cell. Commits are then cut back until no committed move waits on one that isn't, which keeps the joined plan deadlock-free. Robots the change doesn't touch keep moving while the planner works.
- **Eager planning** (`--no-eager` turns it off). The engine also plans between ticks: a map change is sent to the planner the frame it arrives, and a result is used the frame it lands, instead of waiting for the next 10 Hz tick each time. Robots still only move on ticks. These calls are recorded, so replays stay exact.

Measured live on the virtual table with [scripts/measure_reroute.py](scripts/measure_reroute.py): 4 robots, a 60 ms camera delay, a box dropped onto a route every 2.5 s, 45 s per mode, 13–21 reroutes each (single runs, so the tails are rough):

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

## Run

From this folder, with the repository's venv active:

```bash
pip install -r requirements-dev.txt
```

`requirements.txt` lists what v3 itself needs (pygame, numpy, OpenCV without its GUI, Pillow); the dev file adds the test tools.

```bash
python -m pytest tests
```

The tests include two sets of 1,000 random event sequences (M2a and M2b), so the full run takes a few minutes. For a quicker run with 100 each, set `V3_QUICK=1`.

```bash
python scripts/simulator.py
```

Opens the simulator. Options: `--robots 8`, `--rows`, `--cols`, `--seed`, `--person` (start with the person walking), `--no-predict` and `--margin` (see M5b), `--budget-ms` (planning budget per replan) and `--in-process` (plan in the window's own process, to compare frame times).

| Input | Action |
|---|---|
| Left-drag on empty floor | Draw walls |
| Right-drag | Erase walls |
| Drag a robot or a goal | Move it |
| `Space` | Pause or resume |
| `S` | One step while paused |
| `P` | Person on or off |
| `R` | Restart the same layout |
| `N` | New layout |
| `Esc` | Quit |

```bash
python scripts/replay.py --synthetic
```

Runs the rendered session through perception and the engine, and prints the time each stage takes.

```bash
python scripts/live.py --virtual
```

The live window on the virtual table (no camera needed). `--realism indoor|phone|harsh` makes the rendered camera look more like real footage. With a calibrated camera: `python scripts/live.py --device 0 --camera camera.json`; a phone running an IP-camera app works too, with its stream URL as `--device`. `--cut shared --no-eager` starts in the M2b replanning mode. `python scripts/measure_latency.py --device 0` measures the camera's own delay. For a real clip: `python scripts/replay.py clip.avi --camera camera.json --reference reference.png --robots "0,4>11,4; 5,0>5,7"`.

```bash
python scripts/calibrate.py board --out board.png
```

Setting up a real rig: `board` and `markers` write the sheets to print, `camera --images photos/` calibrates the lens, `table` writes the table spec to edit, and `reference clip/ --camera camera.json` takes the empty-table photo. `python scripts/record_session.py --device 0` records a session. `scripts/record_perception.py` re-records the perception GIF.

```bash
python scripts/fetch_movingai.py
```

```bash
python scripts/benchmark.py
```

`fetch_movingai.py` downloads four maps from the [MovingAI MAPF benchmark](https://movingai.com/benchmarks/mapf/index.html) (Stern et al. 2019) into `data/`, which git ignores, and checks each file against a pinned SHA-256. Without them, the benchmark runs the random layouts only.

```bash
python scripts/robots_demo.py                    # simulated robots through a series of failures
python scripts/train_floor.py                    # render the data, train the floor model, score it (about 7 minutes)
python scripts/improve_demo.py                   # one full turn of the self-improvement loop (about 4 minutes)
```

`measure_crossings.py`, `measure_hand.py`, `measure_reroute.py` and `realism_report.py` in `scripts/` reproduce the tables above.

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
- **Rotations are rare in practice.** None of v2's plans in these runs contained one. [tests/test_planner.py](tests/test_planner.py) shows a case where plain CBS returns one and v3 rules it out.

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
