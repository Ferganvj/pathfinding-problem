# v3 plan: live replanning, then the real world

*Revised 2026-12-19 after two independent literature reviews ([REVIEW.md](REVIEW.md)), and extended with a machine-learning perception track. M9, mapping while walking, was added on 2026-12-29.*

**Where it stands (2026-12-29):** M1 to M8 and M9a are built and tested on rendered pictures and simulated robots. Everything that needs a real camera, phone or robot is open.

Sources for the design choices below are listed in REVIEW.md.

## Goal

Robots keep moving while the world changes. When an obstacle appears or disappears, each robot replans from where it is and carries on, never colliding. First the changes come from mouse clicks in a simulator, then from recorded camera video, then from a live camera over a real floor, and finally with real robots. Perception grows from simple, predictable image processing to learned models that understand the space and get better over time.

v2 stays as it is: a finished, documented piece. v3 is a new folder that reuses v2's planner code as its starting point.

## The loop v3 is built around

```
  sense              update map            replan                    execute
  (mouse → video     (free / blocked /     (from the commit cut,     (dependency-graph executor
   → camera → ML)     unknown per cell)     with a time limit)        + per-move safety check)
       ↑                                                                    │
       └────────────────────────────────────────────────────────────────────┘
```

Only "sense" changes between milestones. Everything after it is written once and tested without any UI or hardware.

## Architecture

```
v3-live-replanning/
  planner/      CBS + space-time A*, LaCAM with a PIBT generator, the fallback chain; no UI imports
  engine/       replan triggers, plan validation, the dependency-graph executor, the planner process
  world/        map snapshots (free/blocked/unknown), what applies them to the engine, tracking of moving things
  sources/      where pictures come from: a camera or stream, a recording, the virtual table
  perception/   calibration, detection, per-cell filtering, the renderer
  learn/        the floor model, its training data, the gate and the improvement loop
  robots/       signed protocol, reference firmware, fleet controller, simulated robots
  mapping/      M9: a map from a phone carried through a room, robots drawn into its video
  sim/  live/   the two pygame apps: the simulator and the camera window
  docs/         one guide per part, with the measurements
  tests/        unit, property-based (Hypothesis), fault-injection and perception regression tests
  scripts/      apps, calibration, recording, training, benchmarks and measurements
```

**MapSource** returns a full snapshot each time: `{timestamp, grid of free/blocked/unknown, source_healthy}`, and from M5b also `tracks` (moving obstacles with an estimated velocity). The engine works out what changed. "Unknown" (a hand in view, a hidden marker) counts as blocked, and if it touches a robot, that robot stops.

The ML code (PyTorch and friends) is an optional install extra, so the planner, simulator and their tests never need it.

## Planning: fallback chain

1. **LaCAM, using PIBT to generate moves,** for the first half of the budget (about 100 ms in all). It usually finds a valid plan within a few milliseconds. LaCAM is complete: given enough time it finds a solution whenever one exists. It is not guaranteed to finish within any one deadline, so its search **is kept and continued on the next tick** instead of being restarted (the approach of Real-Time LaCAM, SoCS 2025). Standalone PIBT is not a separate step: LaCAM already runs it, and on its own it only guarantees arrival on maps without dead ends.
2. **CBS with a hard time limit** for the rest of the budget; A* receives the same deadline, so the limit holds. If LaCAM found a plan, CBS tries to replace it with an optimal one. If LaCAM didn't, CBS still gets its turn: some layouts (a robot parked in the only entrance to another's goal) are slow for LaCAM's exhaustive search and easy for CBS.
3. If no valid plan is ready: robots **hold** (see Execution). Holding is the only option guaranteed to be ready in time.

*Changed in M2a:* the order was CBS first, then LaCAM. The M2a part 1 benchmark showed CBS-first cost layouts that LaCAM alone solves, and the property-based tests found layouts where LaCAM alone stalls, so both now always get a turn.

**Liveness, stated precisely:** after the last map change, if the problem (with any temporary goals) is solvable, every robot reaches its goal within a bounded number of steps. M2a tests exactly this.

**Plan stability:** if the current plan is still valid on the new map, keep it. Switch to a cheaper route after a wall is removed only if the gain clears a threshold. This stops routes from flipping back and forth.

## What makes a plan valid

The engine accepts a plan only if all of these hold. The validator checks them independently of the planner that produced the plan.

- It starts exactly at the robots' states after the commit cut (see Replanning).
- Every remaining cell on every route is free (not blocked or unknown) in the current map version.
- No vertex conflicts (two robots in one cell) and no swap conflicts.
- **Its dependency graph has no cycles.** A "rotation", such as four robots circling a 2×2 block in one step, is a legal plan for CBS, PIBT and LaCAM, but each robot then waits for the next one and the executor deadlocks (Hönig et al. 2019). CBS gets an extra rotation constraint, PIBT/LaCAM steps that form a rotation cycle are rejected or repaired, and the validator checks the graph. Following a robot into the cell it is leaving stays allowed: the dependency graph orders those moves safely.
- Each robot's goal is its current goal, or its temporary goal.

## Replanning rules

- **Trigger:** a new blocked or unknown cell on a remaining route, or a robot or goal being moved. A freed cell triggers a low-priority replan.
- **Commit cut (where a new plan starts):** follows Hönig et al. 2019, Algorithm 2. *As built in M2b:* one cut step K for all robots (the first step no robot has started, plus a horizon for planning time), which keeps old and new plan joined into one synchronous plan; if a committed move would enter a new wall, robots finish their current moves and the new plan starts from where they stopped. For each robot, the moves that will still be running when planning is expected to finish (sized from the measured p95 planning time) are committed, together with every move they depend on in the dependency graph. The robots' states after these committed moves are the new plan's start, with time aligned across robots. That way no dependency runs from the new plan back into the old one. A result that doesn't start at the cut is dropped, not patched.
- **Temporary goals:** if a robot's goal is cut off, it stays in the problem with a temporary goal, chosen by rule: the nearest free cell that is not another robot's goal and not inside a narrow corridor. Robots without a real goal have the lowest priority, so others can push them aside.
- **Reachable alone vs together:** each robot being able to reach its goal on its own doesn't mean all of them can do so at once. Two robots that must swap ends of a dead-end corridor are each "reachable", but the problem has no solution. The UI shows robots that can't reach their goals together, and goals must be distinct.
- **Process and versions:**
  - The planner runs in its own persistent `multiprocessing` worker, which avoids Python's GIL. The start method is set explicitly, because Python 3.14 changes the Linux default from `fork` to `forkserver`; jobs must be picklable and the entry point needs a `__main__` guard.
  - Each job gets an immutable snapshot with a map version number. Results for an old version are re-validated against the current map, then used or dropped.
  - Only one job runs at a time, and triggers that arrive meanwhile are merged (with a short debounce for camera input).
  - The deadline is cooperative (checked inside CBS and A*). The worker is killed and restarted only if it overruns about twice the budget, since restarting is slow.
  - All timers use `time.monotonic()`.
  - Tests use a synchronous planner and a simulated clock, so runs are deterministic and Hypothesis can shrink failures.

## Execution

- **Action Dependency Graph executor from M2b onward.** Each robot's next move waits until the moves that must come before it at shared cells are done, so the plan's order holds even when robots run early or late.
- **Per-move shield:** before each move, the executor checks the next cell against the latest map, other robots' reservations and the dependency graph. This check is independent of the planner.
- **Holding:**
  - By default a single robot holds (its blocked move waits). The dependency graph makes the robots that depend on it wait too, so this stays safe.
  - All robots hold only on global faults: stale camera frames, a crashed planner, lost localisation.
  - "No new plan yet" is not a fault: robots keep following their current plan as long as it is still valid and passes the shield.
  - For real robots, "hold" means stopping at the next cell boundary, or within braking distance. A robot moving between two cells occupies both.
  - Holding prevents collisions between robots. It does nothing about a hand moving into a robot; that is what the e-stop and the slow speed cap are for.
- **Watchdogs:** camera frames older than N ms put all robots on hold. Real robots also stop when they miss a heartbeat, and there's a physical e-stop.
- **Simulated delays:** in the simulator each robot gets a random speed factor and occasional stalls, so tests cover real-robot timing.

## Timing budget (from M4)

*Found in M2b:* a full Python garbage collection over a large heap paused a process for about 150 ms. The real-time loop (M3 on) should call `gc.freeze()` after start-up and keep long-lived data small; the planner process is less exposed because its heap stays small.

Set one end-to-end target from sense to act: camera exposure and transfer, perception, per-cell filtering (hysteresis adds delay too), planning, and sending the command. Obstacles are inflated by the robot's radius **plus** latency × robot speed, so a robot never relies on a map that is already out of date by the time it moves.

## Security

- Never unpickle data that arrives over the network; robot messages use a plain, validated format.
- Image files loaded as floor plans go through Pillow's size limit, so an oversized image can't exhaust memory.
- Robot links (M6): a pre-shared key, HMAC-SHA256 on every message, increasing sequence numbers and a per-session nonce. Robot firmware enforces a speed cap and a heartbeat stop, and each command moves at most one cell, so a lost link stops a robot within one cell.
- Model files (M7–M8): load with `torch.load(weights_only=True)` (the default since PyTorch 2.6) or use safetensors; pin the hashes of downloaded pretrained weights.
- Dependencies pinned with a lockfile and checked with pip-audit or Dependabot.
- On WSL2, usbipd-win adds a firewall rule for local subnets and keeps device sharing across reboots: unbind the camera when it isn't in use.
- Recordings may show people. Raw video stays out of the public repository.

## Milestones

### M1 · Planner core, faster
- Copy the planner from v2 and port its tests. Remove the congestion term from the core: CBS ranks nodes by path length, so A* must use the same cost.
- Replace v2's node cap (200 by default, 240 in the app) with the time limit; deadline-aware A*.
- Add the rotation constraint to CBS.
- Algorithmic speed-ups:
  - a true-distance heuristic (a backward search from each goal, recomputed when the map changes)
  - tie-breaking toward fewer conflicts
  - splitting on cardinal conflicts first
  - reasoning about robots parked on their goals
- Constant-factor speed-ups: a heap for the open list, tuple state keys.
- `scripts/benchmark.py` on our maps, on dense 12×8 tabletop layouts (8 robots in about 70 free cells is the real operating point), and on 3–4 standard [MovingAI MAPF maps](https://movingai.com/benchmarks/mapf.html). It reports the **share solved within the 100 ms budget and p95/p99 latency**, not just the median.
- **Done when:** ported tests pass, and the share solved within 100 ms beats v2 on the same layouts at the same budget, measured by the same script. (For reference, at a 1 s budget, v2 solved 29, 26 and 18 of 30 layouts for 8 robots on 22×16 at 10, 20 and 30% obstacles.)

### M2a · Replanning engine, synchronous
- Fallback chain (persistent LaCAM → CBS → hold), plan stability, temporary goals, the plan-validity rules above.
- A synchronous planner and a simulated clock.
- A minimal pygame viewer as a debugging aid (not the M3 app).
- An independent validator, run over every step of every run:
  - no two robots in the same cell, no swaps, no rotation cycles
  - no teleports at replans, only legal moves, never on a blocked cell
  - the liveness property: after the last map change, every robot that can reach its goal does so within the bound
- Hypothesis stateful tests: random sequences of add wall, remove wall, move goal, delay robot and tick. Failing cases shrink to short reproducible scripts.
- **Fault injection:** a deliberately broken planner that returns colliding or cyclic plans must be caught by the validator every time.
- Record and replay of every input, with seeds, so any bug reproduces.
- **Done when:** 1,000+ random sequences pass, the broken planner is always caught, and a run with CBS's budget forced to zero still completes through LaCAM.

### M2b · Executor and planner process
- The ADG executor, the commit cut and the shield.
- The persistent planner worker with versioned snapshots and merged triggers.
- Simulated speed differences and stalls.
- **Done when:** the M2a tests also pass with the executor and delays switched on, and no run deadlocks.

### M3 · pygame simulator
- A 60 FPS window with v2's floor-plan look and legend. Draw and erase walls, and drag robots or goals, while robots move.
- A scripted "person" that walks across the floor, to test moving obstacles before the camera exists.
- A status bar showing the planner used (CBS / LaCAM / hold), the plan version, replan latency and conflicts resolved.
- A GIF of a wall appearing and the robots rerouting.
- **Done when:** the frame rate stays steady while the planner runs at full CPU, and robots reroute smoothly around new walls.
- **Built.** Frames with the planner process busy: 3.3 ms median, 17 ms worst; in-process planning stalled frames up to 237 ms, so the worker is the default. Two changes to the engine came with it: moving obstacles are kept apart from walls (`set_obstacles`, replaced every time the person moves), and a robot can be picked up and put down (`move_robot`; if it's mid-move, after that move). Temporary goals now also avoid articulation points, after Hypothesis found a stand-in parked in the only way out of a dead end. Not yet checked on a real display.

### M4 · Calibration and recorded-video replay
- Camera calibration (lens distortion), and a homography from the corner markers using all marker corners with RANSAC.
- Classical obstacle detection:
  - compare against a reference photo of the empty table, rather than adaptive background subtraction, which gradually absorbs still boxes
  - refresh the reference only when the table is known to be empty, since lighting drift otherwise shows up as false obstacles
  - or colour segmentation in HSV
- Mask out robot footprints using their markers. Correct for marker height (parallax) with a separate homography or `solvePnP`. The offset is roughly marker height × distance from the camera's axis ÷ camera height; compute it for the real rig.
- Per-cell filtering over time with asymmetric hysteresis (block quickly, free slowly), the unknown state, and obstacle inflation as in the timing budget.
- `ReplaySource` runs all of this on recorded video, so perception gets regression tests that need no hardware. Test clips are kept small and stored with Git LFS or downloaded with a checksum.
- **Start logging data now**, with metadata for session, lighting and camera settings, so M7 has training data.
- Image-file floor plans as a small extra.
- **Done when:** recorded clips produce the expected grids frame by frame in tests, and the end-to-end latency is measured.
- **Built.** No camera yet, so the clips are rendered by a small ray-caster with a realistic lens, noise and lighting drift, and generated when the tests run: no Git LFS needed. The session test passes frame by frame on raw frames and after an MJPG round trip. Pose from the corner markers uses `solvePnPRansac` (IPPE) on all marker corners, which gives the homography plus the pose that parallax correction needs. A cell with any sliver of change is occupied (no ambiguous band), so small obstacles over grid corners block every cell they touch. Snapshots reach the engine through `world/sync.py` (BLOCKED → walls, UNKNOWN → temporary obstacles, unhealthy or stale → all stop). Measured processing latency: about 19 ms per 1280×720 frame; a placed box is BLOCKED 230–300 ms after it is put down. Inflation is computed but left at zero until real robots and the camera's latency are measured (M5). Session logging and floor-plan images are in; logging is untested with a real camera.

### M5 · Live camera, virtual robots
- An overhead webcam above a table, with exposure, white balance and focus locked.
- A small ArUco/AprilTag dictionary with sub-pixel corner refinement.
- Boxes on the table are obstacles; the robots stay virtual, drawn over the live video.
- **Done when:**
  - a box placed or removed triggers a reroute within the measured end-to-end latency
  - a hand over the table drives the affected cells to unknown and the nearby robots hold
  - covering corner markers until fewer than three are visible causes a safe stop (covering one doesn't: three are enough for the pose)
- **Built (software).** No camera yet, so the loop runs on a *virtual table* (the M4 renderer, live, changed by mouse or test). `CameraSource` keeps only the newest frame, stamps it on arrival, asks for exposure, white balance and focus to be locked, and reconnects. `LiveApp` runs perception on a thread and times each reroute. The checks above pass on the virtual table, frame by frame. Measured there: perception 18 ms per frame; camera seeing a new box → new plan in force 606 ms median with the shared cut (see switchable replanning below), mostly waiting for moves already under way (the single commit cut shared by all robots) plus a tick each to submit and collect the planner job. `scripts/measure_latency.py` (screen flash → camera) is ready for the real camera's delay. **Open:** the checks on a real camera, and the real end-to-end latency. A phone streaming over Wi-Fi (`--device <URL>`) can be that camera; no webcam needs buying.
- **Built: switchable replanning.** Two engine features, chosen at start and switched while running, never forced:
  - **Commit cut:** `shared` (M2b) or `per-robot`. Per-robot means each robot commits up to `horizon` steps short of new obstacles, then commits are cut back until no committed move depends on an uncommitted one, so the joined plan's dependency graph stays acyclic.
  - **Eager planning:** `LiveEngine.service()` between ticks.

  Measured on the virtual table, the camera seeing a box → new plan took 573 ms median with shared and ticks only, and 112 ms with per-robot and eager. After M5b's engine fixes: 345 ms (p95 698) and 116 ms (p95 130), see `scripts/measure_reroute.py`. The live window and the simulator default to per-robot and eager; the engine's default stays shared as the reference. The random-sequence tests draw and switch modes mid-run.
- *Found in M5:* the committed step of a moving robot was taken from `progress`, wrong when its plan waits before the move. That affected both cut modes (shared: 1 failure in 180 runs with a delayed planner) and is fixed. Also found: LaCAM's set-up (a distance table per goal, computed twice) ran before its clock started in `solve_lacam`, up to 56 ms on a 20 ms budget with 60 robots; the tables are now shared with the precheck and the clock starts first (within 2 ms of budget). The fallback chain was never affected.

- **Built: realistic virtual table.** Six switchable render effects (shadows, uneven light, drifting light, flicker, blur, compression), presets and three box colours, all off by default. Four switchable perception options for what they exposed: local light correction, robot-shadow masking (light direction estimated from the shadows), a new-edge cue for objects close to the table's colour, and marker re-detection. With the options on, no obstacle is missed under any effect tested, pale boxes included. Box shadows remain the main false-block source and are left to M7 on purpose (a grey box and a shadow look alike). *Found:* the table pose needed all 12 corners as RANSAC inliers of a minimal-sample model, so three good markers could be rejected; inliers are now decided against the refined pose.

### M5b · Moving obstacles (people, carts)
Until this milestone, a moving obstacle is just cells that turn blocked, then free again, from one snapshot to the next. The safety layers keep robots out of those cells, but the planner only knows where the obstacle is now, not where it's going. So a person crossing the floor causes a replan almost every step, and robots about to step into the person's next cell have to hold. The v3 preview shows exactly this.

- **Track:** group blocked cells that aren't explained by the static map or by robot markers into objects, follow them from frame to frame, and estimate each one's velocity, for example with a constant-velocity Kalman filter.
- **Predict:** turn each track into the cells it will probably occupy over a short horizon (about 1–3 s), with the predicted area growing with uncertainty.
- **Plan around the prediction:** add the predicted cells as time-indexed constraints, `(cell, t)`, which CBS and A* already support. Safe Interval Path Planning (SIPP; Phillips & Likhachev, ICRA 2011) is the standard single-robot method for known moving obstacles, and an option if time-indexed constraints get slow.
- **Safety doesn't depend on the prediction:** the shield still uses what the camera sees now, plus a margin. The prediction only reduces holds and replans. People always have right of way: if a predicted path comes close, the robot holds rather than squeezing past.
- **Tests:** simulator runs and recorded clips of a person crossing, measuring holds and replans per crossing and the minimum distance to the person.
- **Done when:** with prediction on, a crossing causes fewer holds and replans than without it, and the minimum distance to the person never drops below the margin.
- **Built.** Tracker with a constant-velocity Kalman filter on occupied cells, a 1.5 s forecast, per-robot `(cell, step)` constraints in CBS and LaCAM, and giving way in the executor. Switchable (F); the engine's default and the reference is without a forecast. SIPP wasn't needed.
  - *Waits needed a rule of their own.* The executor drops planned waits, since only the order of moves matters. That is wrong for a person, who isn't part of the plan's order. A planned wait is now kept while leaving early would meet the forecast.
  - *Simulator: done-when met* at normal and fast pace: 1.27 replans per run against 3.12, and 2.38 against 5.05. No shield holds in either mode, never closer than one cell. A slow walker gives slightly more replans (1.72 against 1.49), and robots pause 15–20 % more in all cases.
  - *Camera path: not met yet.* A hand on the virtual table is tracked well, and robots spend 7–39 % less time under it, but replans go either way with speed and robots stop more. Off by default in the live window until real footage says otherwise.
- *Found in M5b:* plans under way were thrown away on every map change, which starved the planner when changes came faster than plans; and the per-robot cut could commit robots to nothing but waits under constant replanning. Both fixed.
- **Open:** recorded clips of a real person or hand; people who don't give way to robots (the scripted person does).

### M6 · Real robots
- Small robots carrying markers. The M2b executor is reused unchanged.
- Heartbeat watchdogs, an e-stop, and parallax-corrected localisation.
- Secure robot links as described under Security.
- On WSL2, robots on the network can't reach Linux under the default NAT networking: use WSL's mirrored networking mode with a firewall rule, or run on native Linux.
- **Done when:** 4–8 robots run a delay-tolerant demo with no collisions, and every failure tested ends in a safe stop.
- **Built (against simulated robots).** `robots/`: signed protocol, reference firmware, fleet controller, UDP link, and a simulation with uneven robots and a lossy radio. The executor needed two small hooks (`finish_move`, `cancel_move`), because a real move ends when the camera sees it, not after a number of ticks. After an independent review, robots that can't be counted on leave the plan and rejoin it (`leave`, `join`, replacing `cancel_move`), stops are numbered, and heartbeats must be fresh. *Done-when met in simulation:* 4–8 robots arrive at 20 % message loss without touching, and every failure tested ends in a safe stop. **Open:** real robots, their firmware, a physical emergency-stop button, and the key exchange in practice (the simulation makes its keys up at start).
- *Found in M6:* a replayed greeting could end a session; two reconnect bugs under message loss; and robots were boxed in by their own shadows until the shadow estimate fitted the whole shape.

### M7 · Learned perception
The classical pipeline from M4–M5 stays as the baseline, the fallback and a cross-check. Learned models add understanding on top of it; they don't replace the safety layers.

**M7a, can start after M5 and before buying robots for M6:** free-space and environment models, tested with marker-topped dummy blocks standing in for robots.

- **What the model predicts:** floor vs not-floor. Robots come from their markers, and an obstacle is anything that is not floor and not a robot. "Obstacle" can be any object, so it isn't trained as a fixed class. "Unknown" comes from the model's uncertainty, not from a class.
- **Start simple:** the camera and grid are fixed, so the first model classifies each grid cell of the rectified image. Labels are then cell clicks, and the metric matches what the planner uses.
- **Models that fit 4 GB of VRAM:** torchvision's LRASPP-MobileNetV3 (3.2 M parameters) or DeepLabV3-MobileNetV3 as a baseline. With little data, a frozen DINOv2 backbone with a small head. Train with mixed precision. Avoid Ultralytics models unless their AGPL-3.0 licence is acceptable.
- **Environment pre-training:** anomaly detection trained only on photos of the empty table (PatchCore, from the anomalib library). It learns what the working area normally looks like and flags anything new, without labels.
- **Labels:**
  - markers and the classical masks label most data automatically, but are treated as noisy: ignore a band around mask edges, and never treat a missed marker as floor
  - find likely label errors with cleanlab (confident learning)
  - SAM 2 inside CVAT or Label Studio speeds up the hard cases; its masks are reviewed too
  - the model's own predictions are never fed back as labels without human review, because it would reinforce its own mistakes
- **Test set:**
  - labelled by a person and independent of the classical pipeline, otherwise "beats classical" can't be measured
  - split by session, day or lighting, never by random frame, since neighbouring frames are near-copies
  - named slices: shadows, glare, hands, floor-coloured objects, new objects (the realistic virtual table renders all but glare, with exact labels, so pre-training data needs no camera)
  - metrics per cell, with bootstrap confidence intervals: **missed-obstacle rate** (the main safety metric), false-block rate, robot-vs-obstacle confusion, flicker on static scenes, latency
  - one sealed test set used rarely, plus fresh sets added over time, so repeated checks don't overfit it
- **Uncertainty:** temperature scaling on a calibration split, a small ensemble of 3–5 models, and a threshold for "unknown" set with conformal risk control. Its guarantee assumes no distribution shift, so drift is monitored too.
- **Combining classical and learned output (written rule):**
  - by default a cell is blocked if either source says so
  - the model may clear a classical false positive (a shadow, say) only at high calibrated confidence, only after the slow "free" hysteresis, never next to a robot's committed moves, and never where a marker or the anomaly detector disagrees
  - a "robot" the model sees without a marker is never treated as free space: it becomes unknown, and a robot whose marker is lost is stopped
- **Done when:** the learned source lowers the false-block rate without raising the missed-obstacle rate on the held-out set, and the robots still stop safely whenever the model is unsure or disagrees with the markers.
- **Built (M7a, on rendered data).** (The numbers in this entry were measured on one table only; see [docs/learning.md](docs/learning.md) for the current ones.) The cell-level starting point above, as a numpy ensemble over 10 mm tiles, so no PyTorch or pretrained weights are needed yet. On 135 sealed sessions: missed cells 4.72 % → 0.12 %, false blocks 7.0 % → 3.7 %. *Done-when met on rendered data;* a real test set labelled by a person is still needed. Differences from the plan: the anomaly check keeps PatchCore's idea (a memory of normal patches) with hand-made features instead of a pretrained network, and shows itself the empty table under made-up shadows, because without that it vetoed every shadow. Larger models (MobileNetV3, DINOv2) wait for real footage to show they are needed.

### M8 · Continuous improvement (closed loop, gated)
- **Collect:** log frames where the model is uncertain, where it disagrees with the markers or the classical pipeline, or where a human overrides it. Also log a random sample, so the data isn't biased toward hard cases.
- **Retrain offline** on the full dataset collected so far, which avoids forgetting earlier cases. Each model gets a manifest: dataset hash, code commit, configuration, seed and metrics.
- **Gate before deploying:** a new model goes live only if no test slice gets worse on the missed-obstacle rate (checked with a paired test), and it passes the perception regression tests. Otherwise it's discarded. It runs in shadow mode first (predicting alongside the live model, without control), and rolling back is one step.
- **Monitor:** the unknown rate and the disagreement rate, to catch drift.
- **Not done live:** the model isn't updated online inside the control loop. Unchecked online learning can drift or forget earlier cases without anyone noticing, and the safety checks rely on predictable perception.
- **Done when:** at least one full cycle (collect → retrain → gate → deploy) improves the measured metrics, and a deliberately worse model is rejected by the gate.
- **Built (on the virtual table).** Collect, label, retrain, gate, trial, deploy, watch and roll back, all automatic. *Done-when met:* one full turn cut false blocks from 8.1 % to 7.0 % on sealed sessions with misses unchanged within noise, and a damaged model was refused. Labels never come from the model. Each cycle renders fresh gate sessions. After an independent review: a real camera needs a person's OK before a new model is tried, the first model stays a yardstick, and one lucky live frame no longer decides.
- *Learned while building it:* (1) a candidate must be tuned to the live model's miss count, otherwise it buys fewer false blocks with a few more misses and the gate rightly refuses it; (2) conformal calibration needs at least 49 sessions with obstacles before it may clear anything at 2 % risk; (3) numpy's maths library slows training 8-fold when it uses all cores on small matrices.
- **Open:** a labelled test set and gate sessions from a real camera.

### M9 · Mapping a room while walking
*Added 2026-12-29.* So far the camera never moves. Here a phone with LiDAR is carried through a room and the map grows as it goes, which is what a robot in an unknown space has to do. It is one more map source: the planner, engine and safety rules stay as they are.

The phone works out its own position (ARKit); the mapping is ours. Several apps give depth together with position ([compared here](docs/mapping.md#which-app)). Stray Scanner is used for recordings. Record3D is the candidate for live streaming, and RTAB-Map, which corrects its own drift, is the one to compare with in M9b.

- **M9a: map from a recorded walk.** *Done when:* on a rendered room with a known floor plan, no cell with something in it is called free when positions are exact; a person who walks past leaves nothing behind; robots never start a move into a cell that wasn't seen to be free; and a recording in the phone app's format gives the same map. **Built, all met, on rendered depth only.**
  - *Found while building it:* the engine let a robot follow another into a cell that had turned bad under the first one, in the tick it left. This affected the table set-up too. Fixed with `keep_out()`.
  - **Added: robots in the recorded video, and streets.** `augment.py` draws the robots on the real floor, hidden behind nearer things. `--outdoors` follows a slope and treats a kerb as a drop. *Learned:* a plane fitted to the ground's height tilts at a kerb until the road counts as floor; taking the slope from which way the ground faces doesn't.
- **M9b: a real recording, and drift.** Positions that are off by a few percent are the one thing that makes the map unsafe (6 to 25 cells wrongly free in the tests). Match each picture against the map so far, and correct the position. Switchable, and measured against the uncorrected map. A first real recording should come before this, to see how large drift really is.
- **M9c: live.** Stream depth and position while walking. Record3D's library works on Linux over USB; on WSL2 the phone has to be forwarded, or read on the Windows side.
- **M9d: walk, then watch.** The phone, fixed up high, keeps part of the walked map up to date. A marker on the floor, seen in both steps, lines the two up.

## Not in v3's first steps
- Continuous (non-grid) motion and detailed robot shapes.
- More than one camera.
- Lifelong mode, where robots get new goals on arrival and throughput is measured. It's a good optional extra after M3.
- Switchable passing orders in the dependency graph (Su et al. 2024), which let robots swap who goes first at runtime. A possible extension after M2b.

## Open questions
- Number of robots: 4–8 physical robots fits a tabletop, which is only about 10×7 to 12×8 cells.
- Cell size: robot diameter plus a safety margin plus latency × speed.
- Which robots to buy for M6: decide once M5 and M7a work.

## Decided
- **Compute for M7–M8:** the laptop's NVIDIA GeForce RTX 3050 Ti Laptop GPU, with 4 GB of VRAM, used through CUDA. That fits the small models above with mixed precision; larger foundation models are used offline for labelling only, if they fit.
- **Platform:** v3 must run the same on native Linux and on WSL2 (Windows), so moving between them changes no code.
  - GPU: on native Linux, the NVIDIA Linux driver plus a CUDA-enabled PyTorch build. On WSL2, the Windows NVIDIA driver provides CUDA inside Linux; no Linux display driver is installed in WSL. WSL2 restricts pinned memory, so the data loader's `pin_memory` may need to be off. Code picks the device at runtime (`cuda` if available, else `cpu`) and never assumes one.
  - Memory: WSL2 gets half the host's RAM by default (7.8 GB here). Raise it in `.wslconfig` for training.
  - Camera: on native Linux, a USB webcam works directly through V4L2. WSL2 doesn't see USB devices by default; forward the webcam with usbipd-win (current WSL kernels already include the webcam driver, so no custom kernel is needed), or read the camera on the Windows side and stream it in. While forwarded, Windows can't use the camera. Measure the frame rate over the forwarding. CameraSource takes a device index or a stream URL, so both setups work.
  - Display: pygame needs a display. Native Linux has one; WSL2 uses WSLg (Windows 11, or Windows 10 build 19044+). Tests run headless with `SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy` everywhere.
  - Networking: see M6 for reaching robots from WSL2.
  - Keep the repository on the Linux filesystem, not under `/mnt/c`, for speed.
  - No OS-specific paths or shell commands in code; use `pathlib`, and keep config in one file.
  - CI runs the tests on Linux, CPU only, installing CPU-only PyTorch when the ML extra is tested; GPU training is a local step.
- **LaCAM:** our own implementation, written from the papers (not Kei18's reference code), so it follows v3's rules (no rotations, resumable search) and is fully tested.
- **Labelling time:** no deadline; this is an ongoing project. Labelling happens in short sessions as data comes in. M8's loop already favours that: each retraining round only needs the newly logged hard cases corrected.
