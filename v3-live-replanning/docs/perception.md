# Perception

How a picture of the table becomes the map, tested on rendered frames. [Back to the overview](../README.md).

## Calibration, perception and replay (M4)

Code: [perception/](../perception/), [sources/](../sources/), [world/](../world/).

![The camera view with detected obstacles, and three virtual robots replanning around them](v3-perception.gif)

There is no camera yet, so everything here is tested on rendered frames. A small ray-caster ([perception/synth.py](../perception/synth.py)) renders the tabletop through a realistic lens (a tilted, off-centre camera with barrel distortion), with sensor noise and lighting drift, so the truth is known exactly. That is a test bench, not a claim about real footage: real clips replace it as regression tests in M5.

- **Lens calibration** with a printed ChArUco board ([perception/calibrate.py](../perception/calibrate.py)). In the tests, the recovered lens model puts points on the table within 2 mm of where they really are.
- **Table pose** from the four corner markers, using every marker corner with RANSAC, so one misread marker is outvoted. Three of the four markers are enough. The pose stays locked while it moves less than a pixel, so noise doesn't shake the map, and a camera that really moved is followed after 3 frames.
- **Top-down view** of the grid in one remap, lens distortion included.
- **Obstacles** are found by comparing with a photo of the empty table, not by adaptive background subtraction, which slowly learns a box that stays put. Overall brightness is normalised first, so slow lighting drift doesn't read as obstacles. Any sliver of change blocks a cell: a 22 mm box over a grid corner blocks all four cells. The reference is only refreshed after checking the table is still empty apart from lighting.
- **Robots** carry an ArUco marker on top. Their position is found where the marker's ray meets the plane at the robot's height (parallax correction): within 2 mm in the tests, against more than 15 mm of error near the edge of the view without the correction. Robots are masked out, so they never count as obstacles.
- **Not knowing is a state.** Cells where something is moving (a hand) are UNKNOWN, not BLOCKED. Every cell starts UNKNOWN, blocks after 2 frames and frees after 10 (about 70 ms and 330 ms at 30 fps): a missed obstacle can cause a collision, a false one only a detour. A robot whose marker disappears makes the cells around it UNKNOWN, and if fewer than three corner markers are visible, the whole snapshot is unhealthy.
- **Into the engine** ([world/sync.py](../world/sync.py)). BLOCKED cells become walls, UNKNOWN cells temporary obstacles, robots the camera sees become obstacles for the engine's virtual robots, and a robot whose cell turns BLOCKED or UNKNOWN stops. An unhealthy snapshot, or none for 0.5 s, stops every robot.
- **Obstacle inflation** is computed from robot size, speed and latency (`inflation_cells`), but switched off by default: the right value depends on the real robots and the measured camera latency, so it is set in M5.
- **Latency,** replaying the rendered session at 1280×720 on this laptop ([scripts/replay.py](../scripts/replay.py)): perception takes 18.5 ms per frame (median; 21 ms p95), and an engine tick with planning 0.1 ms (3 robots on 12×8). A box put down by hand is BLOCKED 230–300 ms later; most of that is waiting for the hand to clear, then 3 frames of UNKNOWN and 2 to block. The camera's own exposure and transfer time can't be measured without a camera.
- **Session logging** ([perception/logger.py](../perception/logger.py), [scripts/record_session.py](../scripts/record_session.py)): frames, timestamps and metadata (lighting, camera settings, which calibration), ready for replay now and as training data for M7. Sessions go to `data/`, which git ignores. Not yet run against a real camera.
- **Floor plans:** `python scripts/simulator.py --map plan.png` turns dark pixels into walls. Images are size-checked before they are decoded.
- **Tests:**
  - [tests/test_perception.py](../tests/test_perception.py) runs a scripted session frame by frame: robots put down, a box placed by hand, lighting dimming by 15 %, a hand hiding a robot, a tall box placed, the first box taken away, and two corner markers covered. It checks that no cell under a box is ever reported free, no empty cell is reported blocked, robots are within 3 mm, a hidden robot's cell is UNKNOWN and the pose loss is reported. It runs again after a round trip through a compressed (MJPG) video file, where about 2 % of marker detections drop; those frames must still be safe.
  - An end-to-end test drives three virtual robots from the same frames. They must never start a move into a cell the camera reports BLOCKED or UNKNOWN, must stop while the pose is lost, and must arrive. With the sync changed to ignore UNKNOWN cells, the test fails.
  - [tests/test_world_sync.py](../tests/test_world_sync.py) and [tests/test_rig_tools.py](../tests/test_rig_tools.py) cover the sync rules, logging, floor plans and the calibration tool from printed board to reference photo.

**Known limits of the classical pipeline:**
- An obstacle must differ in colour from the table. A box close to the table's colour can be missed; that is part of what M7's learned model is for.
- Shadows, uneven light, blur and compression: see *Realistic virtual table* below, which measures them and adds switchable options for each.
- Tall objects also block cells just behind them as seen from the camera. That's on the safe side.

## The live loop (M5)

Code: [live/](../live/), [sources/camera.py](../sources/camera.py), [scripts/live.py](../scripts/live.py). Its checks on a real camera are still open. No camera has been connected yet, so everything below runs against a *virtual table*: the rendered rig from M4, running live, where boxes, a hand and covered markers are added by mouse or by a test.

- **Camera source** ([sources/camera.py](../sources/camera.py)). A capture thread keeps only the newest frame, stamped with the time it arrived, so perception never works through a queue of old frames. It asks the driver to switch off automatic exposure, white balance and focus, and reports what the driver accepted. A camera that stops sending frames is reopened.
- **Virtual table** ([sources/virtual.py](../sources/virtual.py)): the same interface, rendering about 30 frames a second, with an optional delay to stand in for a camera's exposure and transfer time.
- **The live loop** ([live/app.py](../live/app.py)). A perception thread turns the newest frame into a snapshot. The main loop applies it, ticks the engine 10 times a second with the planner in its own process, and gives robots new goals when they arrive. It measures how long each reroute takes, from the capture of the frame that showed a new obstacle to the new plan taking effect.
- **The window** (`python scripts/live.py --virtual`, or `--device 0 --camera camera.json` with a camera) looks like the GIF above, with live status: camera frame rate, frame age, perception time and the last reroute time. B takes the reference photo, and goals can be dragged on the map. On the virtual table, a click puts a box down, holding H moves a hand, C covers two corner markers and L dims the light.
- **Measured on the virtual table** (4 robots, 3–5 ticks per cell, a 60 ms simulated camera delay, a box dropped onto a route every 2.5 s for a minute): perception took 18 ms per frame (median), and frames were 98 ms old when used (median). Reroute times per mode are in [switchable replanning](engine.md#switchable-replanning).
- **Camera latency tool** ([scripts/measure_latency.py](../scripts/measure_latency.py)). It flips a patch on screen between black and white and times how long the camera takes to show each flip. That covers the part of the loop rendered frames can't: exposure, transfer and the driver. It's tested on synthetic data only.
- **Tests** ([tests/test_live_app.py](../tests/test_live_app.py), [tests/test_camera.py](../tests/test_camera.py)) step the loop frame by frame on the virtual table:
  - Cells start UNKNOWN, and robots wait until the table has been seen.
  - A box dropped on a route makes the robots avoid it within 0.5 s; once the box is seen, the new plan follows within one engine tick plus one frame. Taking the box away frees the cell again.
  - A hand hovering ahead of a robot makes those cells UNKNOWN; that robot holds, and a robot elsewhere carries on.
  - Covering one corner marker changes nothing (three are enough). Covering two stops every robot until they are uncovered.
  - A camera that goes quiet for longer than 0.5 s stops every robot.
  - The window runs headless on the virtual table, and the camera source keeps only the newest frame and reconnects after a failure.

## Realistic virtual table

The M4 renderer drew a clean, evenly lit table. Real footage won't be, so the renderer now has six effects, each switchable ([perception/synth.py](../perception/synth.py), `Realism`):

- **shadows**: boxes, hands and robots cast soft shadows onto the table, away from a light at a set direction and height
- **uneven**: a bright patch, as from a lamp or window to one side
- **drift**: that patch moves slowly, as daylight does
- **flicker**: exposure varies a little from frame to frame
- **blur**: slight defocus
- **jpeg**: compression, as in a phone's Wi-Fi stream

There are also presets (`off`, `indoor`, `phone`, `harsh`) and three box colours: cardboard, grey, and a pale grey close to the table itself. With every effect off, frames are identical to before, so the M4 tests are unchanged.

Measured against these, the M4 pipeline had four weak spots. Each now has a perception option ([perception/pipeline.py](../perception/pipeline.py), `DetectParams`), off by default there so M4 stays the reference:

- **`lighting="local"`**: brightness is corrected per 64 px block (median over pixels that still match the table's colour) instead of once for the whole frame, so a moving bright patch no longer reads as obstacles.
- **`robot_shadows`**: the direction and length of robots' shadows are found by fitting the shadow's shape around all robots at once, No light direction is configured. What looks like a robot's own shadow then no longer blocks a cell, but doesn't clear one either, because something grey could be standing in it: the cell keeps its state unless the learned model can tell. Box shadows are left alone on purpose: a grey box and a shadow look alike, and missing a box is the worse error.
- **`edges`**: a cell with new edges (not in the reference photo) counts as occupied. That finds boxes close to the table's colour by their outline.
- **`marker_retry`**: a marker (robot or corner) that was just lost is looked for again around where it was, enlarged 2× with a finer detector.

![The same rendered frame under a drifting light: the M4 pipeline blocks 52 of 92 empty cells, the pipeline with the four options blocks 2](v3-realism.png)

*One frame of the scripted session, with the light drifting across the table. Left, the M4 pipeline reads the brighter side as obstacles: 52 of 92 empty cells blocked. Right, with the options on: 2, both next to the box. Rendered with [scripts/record_realism_still.py](../scripts/record_realism_still.py).*

The live window turns all four on. Results on the scripted 190-frame session, counted in cell-frames (one cell wrong in one frame), M4 pipeline → all four options:

| Effect | Pale boxes missed | False blocks (cardboard) | Robot markers dropped | ms per frame |
|---|---|---|---|---|
| none | 292 → 0 | 0 → 159 | 0 → 0 % | 19 → 27 |
| shadows | 220 → 0 | 1408 → 1308 | 0 → 0 % | |
| uneven | 292 → 0 | 0 → 159 | 0 → 0 % | |
| drift | 244 → 0 | 3313 → 159 | 0 → 0 % | |
| flicker | 292 → 0 | 0 → 159 | 0 → 0 % | |
| blur | 292 → 0 | 118 → 161 | 58 → 24 % | |
| jpeg | 292 → 0 | 0 → 159 | 9 → 0 % | |
| phone preset | 220 → 0 | 1072 → 1375 | 68 → 7 % | |
| harsh preset | 133 → 0 | 3266 → 2211 | 67 → 47 % | |

- **Cardboard and grey boxes are never missed**, under any effect, with either setting. With the options on, pale boxes aren't missed either.
- **The cost is false blocks and time.** On a clean image, the edge option adds about one false cell per frame: 145 of the 159 are next to a box, where an edge on a cell line counts for both cells. Under blur and the phone preset they add some too. That's the safe direction: a detour, not a collision. Perception takes about 8 ms more per frame.
- **Box shadows stay the main source of false blocks** (shadows, phone, harsh), and the harsh preset still loses almost half of the robot markers. Telling a shadow from a dark object is what the [floor model](learning.md) is for.
- **Robots whose marker is lost before it was ever seen** read as obstacles (BLOCKED), which is just as safe as UNKNOWN. A test checks that a robot without a visible marker is never on a FREE cell.

`python scripts/realism_report.py` prints the full table (every effect × box colour × setting). In the live window, `--realism phone` starts with a preset, 1–6 switch the effects, O changes the colour of boxes put down next, 7–0 and M switch the perception options and `--perception reference` starts with the M4 pipeline. [tests/test_realism.py](../tests/test_realism.py) checks each effect and that each option fixes what it targets without missing an obstacle.

*Found while building this:* a real bug in the table pose, fixed outright. RANSAC's final pose comes from a minimal sample, so with exactly three corner markers visible, one good corner could land just outside its 3 px threshold, and the tracker, which needed all 12 corners as inliers, reported the pose lost. Every robot stopped for no reason. It showed under the phone preset while a hand covered the fourth marker, with every corner within 1.3 px of the truth. The pose is now refined first, and inliers are decided again against the refined pose.

**Still to do for M5,** with a camera ([docs/iphone.md](iphone.md)): run the checks above on the real table and measure the real latency end to end. The scripts are ready: [scripts/calibrate.py](../scripts/calibrate.py) for the rig, [scripts/measure_latency.py](../scripts/measure_latency.py) for the camera, and [scripts/record_session.py](../scripts/record_session.py) for the first real regression clips.
