# v3: live replanning

Several robots share a grid. While they drive, walls appear, people walk through and goals move, and the robots replan on the move, without colliding. The map comes from a simulator you can draw in, or from a camera above a table.

![Eight robots reroute around a person and a wall drawn while they move](docs/v3-sim.gif)

*A person walks through (amber: where they are heading) and a wall is drawn across several routes.*

**What is real and what isn't.** Planning, the engine and the simulator are complete. The camera, learning and robot parts are tested on rendered frames and simulated robots. No real camera or robot has been connected yet; [an iPhone above a table](docs/iphone.md) is next.

## Results

| | |
|---|---|
| **Plans in time** | 309 of 310 benchmark layouts solved within 100 ms, 98 % of them optimally where the optimum is known. v2's planner solves 191. |
| **Replans fast** | 116 ms (median) from the camera seeing a new box to a new plan in force, 130 ms for 95 % of them. |
| **Gives way to people** | Fewer than half the replans at walking pace when robots plan around where a person is heading. |
| **Tells shadows from objects** | A small neural network cuts missed obstacle cells from 4.6 % to 1.0 % and false blocks from 7.5 % to 6.1 % per frame, on 163 rendered tables it had never seen. |
| **Improves itself** | It collects its own hard cases, retrains and tests the result. A new model replaces the old one only if it is better and no less safe. In a two-minute demo the gain was small but real: false blocks 7.5 % → 7.2 %. |
| **Fails safely** | Simulated robots never touched in 1,600 runs with random faults piled on top of each other (crashes, lost links, dark camera, jammed robots), and all arrived once the faults were over. |

Measured on one laptop. Each document below says how, and which script repeats it.

## How it fits together

```mermaid
flowchart LR
    C[Camera or simulator] --> P[Perception<br/>what is where] --> M[Map<br/>free, blocked, unknown]
    M --> E[Engine<br/>keep the plan or replace it]
    E <--> W[Planner process<br/>LaCAM, then CBS]
    E --> X[Executor and shield<br/>who may move now] --> R[Robots]
    R -. seen by .-> C
```

Three ideas carry most of it:

- **Keep the order, drop the clock.** A plan says who goes through each cell first. Robots follow that order, not the timing, so one running late makes others wait but never causes a collision.
- **Plan from where robots will be.** While the planner works, robots carry on with moves they are already committed to, and the new plan starts where those end. No robot jumps or reverses because the plan changed.
- **Nothing is trusted alone.** Every plan is checked by code that shares nothing with the planner. A robot that doesn't answer, or isn't where it should be, is planned around. Every move is checked again against the map of that moment. Not knowing what is in a cell counts as blocked. The learned model can't switch any of this off.

## Try it

From this folder, with the repository's venv active:

```bash
pip install -r requirements.txt
```

```bash
python scripts/simulator.py --person
```

Drag with the left button to draw walls, with the right one to erase them. Drag a robot or a goal to move it. `Space` pauses, `P` sends the person in or out, `N` makes a new layout, `F` switches planning around where the person is heading.

```bash
python scripts/live.py --virtual --realism phone
```

The camera pipeline on a rendered table: click to put a box down, right-click to take it away, hold `H` for a hand, `C` covers two table markers. Keys are listed at the bottom of the window.

```bash
python scripts/robots_demo.py
```

Six simulated robots through a crash, a dark camera and a lost connection, as text (`--video out.mp4` films it).

All commands and options: [docs/running.md](docs/running.md).

## Tests

```bash
pip install -r requirements-dev.txt && python -m pytest tests
```

About 540 tests, 10 to 20 minutes (`V3_QUICK=1` shortens the random ones). They include 2,000 random sequences of walls, goals, people and stalled robots, planners broken on purpose, and every robot failure listed in [docs/robots.md](docs/robots.md).

## In detail

| | |
|---|---|
| [Planning](docs/planning.md) | CBS, LaCAM, the time limit, benchmarks |
| [Engine and simulator](docs/engine.md) | Replanning, execution, moving obstacles |
| [Perception](docs/perception.md) | Calibration, detection, the rendered table and its limits |
| [Learning](docs/learning.md) | The floor model and how it improves itself |
| [Robots](docs/robots.md) | Protocol, safety rules, failures tested |
| [Using an iPhone](docs/iphone.md) | Setting up a real table |
| [Mapping while walking](docs/mapping.md) | In progress: a map from an iPhone carried through a room or a street, and the robots drawn into its video. Rendered walks only so far |
| [Plan](PLAN.md) · [Reviews](REVIEW.md) | Why it is built this way, with sources |

## Known limits

- **No real footage yet.** How well the camera and learning results carry over is open.
- **Things the colour of the table.** They are the hardest to see: about 2 % of the cells they stand in are missed in a single frame, against 12 % without the model.
- **Large, crowded maps.** LaCAM is written in Python and too slow for some very tight layouts. Robots then hold safely.
- **Shadows and glare.** A dark box shadow still blocks some free cells, and in harsh light almost half the robot markers are missed for a moment. Both cost detours, not collisions.
- **Planning around a hand** on the small table is a mixed result, so it is off by default there.
