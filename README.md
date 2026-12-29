# Multi-robot path planning with Conflict-Based Search

Plans collision-free paths for several robots on a shared grid. Each robot has its own start and goal. The planner uses Conflict-Based Search (CBS), with a space-time A* search planning each robot's path, and an interactive simulator shows the robots moving.

![Six robots following CBS paths on a 22×16 grid](docs/cbs-demo.gif)

*Six robots on a 22×16 grid with obstacles. Planned on their own, their paths would collide. CBS found and resolved 8 of these conflicts to produce the routes shown. Solid lines are the routes still ahead, faded lines the routes already travelled.*

There are three versions, each building on the one before:

| | |
|---|---|
| [**v1**](#v1-original-a-version-pygame) | One robot at a time finds its way with A* |
| [**v2**](#v2-cbs-simulator-streamlit) | Robots plan together, so their paths never collide |
| [**v3**](v3-live-replanning/) | Robots replan while they move, as the map changes under them |

## v3: replanning while the world changes

![Robots reroute around a person and a wall drawn while they move](v3-live-replanning/docs/v3-sim.gif)

*Eight robots at different speeds. A person walks through (amber: where they are heading) and a wall is drawn across several routes. The robots replan without stopping.*

- **Planning in time.** CBS finds the shortest plans, and LaCAM finds a valid one within milliseconds when CBS would take too long.
- **Moving safely.** Robots run at their own speeds and keep only the plan's *order*, so running late never causes a collision. The planner works in a separate process.
- **Seeing.** A camera pipeline turns a picture of a tabletop into the map, using printed markers and a photo of the empty table.
- **Learning.** A small neural network helps tell shadows from objects. It collects its own hard cases and retrains in the background, and a new version is used only if it passes a test on every kind of scene.
- **Driving robots.** Signed messages over a lossy radio, and a safe stop for every failure tested.

**What is real and what isn't:** the planning, the engine and the simulator are complete. The camera, learning and robot parts are tested on rendered frames and simulated robots, not yet on a real camera or real robots. The [v3 README](v3-live-replanning/) has the measurements, the tests and the known limits.

```bash
cd v3-live-replanning
pip install -r requirements.txt
python scripts/simulator.py --person             # draw walls, drag robots, watch them replan
python scripts/live.py --virtual --realism phone # the camera pipeline on a rendered table
```

## How to run

Tested with Python 3.12.

```bash
git clone https://github.com/Ferganvj/pathfinding-problem.git
cd pathfinding-problem
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### v2: CBS simulator (Streamlit)

```bash
cd v2-cbs-robot
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (usually http://localhost:8501). In the sidebar, press **Solve** to plan and **Start** to animate. To place a robot yourself, choose it under **Place by clicking**, choose whether a click sets its start or its goal, then click any cell on the grid. Clicking a wall removes it. You can also change the grid size, obstacle density, number of agents and congestion settings in the sidebar. The right panel shows the solver log and the CBS constraint tree.

To run the planner without a UI:

```bash
python demo.py
```

This prints the agents, the solve metrics (cost, constraint-tree nodes, conflicts, makespan) and the first few steps of each path.

To run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

The tests check, using their own collision checker, that solved plans never put two robots in the same cell or swap them through each other. They also check that A* respects each kind of constraint and that an impossible swap is reported as having no plan.

### v1: original A* version (pygame)

From the repo root:

```bash
pip install -r requirements.txt
python main.py
```

| Input | Action |
|---|---|
| Left click | Add an agent |
| Middle click | Toggle an obstacle |
| Right click | Set the target |
| Space | Plan and move |
| R | Reset |

![v1: walls drawn, three robots added, target set, then the robots plan and move](docs/v1-demo.gif)

*Walls are drawn with middle-click, robots added with left-click and the target set with right-click. Space plans the routes (red dots) and the robots set off. All three end on the shared target.*

In v1, each agent plans its own A* route to a shared target. v2 builds on this by having the agents coordinate so their paths never collide.

## How it works

This describes v2, the core idea all of v3 builds on. CBS keeps paths collision-free with two layers that work together.

### High level: CBS finds conflicts

First, every agent is planned on its own, ignoring the others. CBS then steps through all the paths one timestep at a time, looking for two kinds of conflict:

- **Vertex conflict:** two agents in the same cell at the same time.
  For example, A and B are both at (5, 3) at t = 7.
- **Edge conflict:** two agents swap cells in the same step, so they would pass through each other.
  For example, A moves (3, 4) → (4, 4) while B moves (4, 4) → (3, 4) between t = 6 and t = 7.

When CBS finds a conflict, it branches the constraint tree into two child nodes. One tells agent A "you can't be there at that time", the other tells agent B the same. Only the constrained agent is re-planned in each child. CBS always expands the open node with the lowest total path cost next.

### Low level: space-time A* respects the constraints

A* searches over (cell, time) states rather than plain grid cells, so waiting in place is a valid move. Every constraint passed down from CBS is checked during the search:

- A **vertex constraint** (agent, cell, t) makes that state illegal, so A* never expands through it.
- An **edge constraint** (agent, from, to, t) removes that move from the neighbour list.

Each step costs 1. When congestion is turned on, A* also adds `congestion(cell, t) × weight` to each step, so agents avoid busy areas when it is cheap to do so.

This repeats down the constraint tree until CBS finds a set of paths with no conflicts. A set found this way has no vertex or edge conflicts, because CBS only accepts a solution once it has checked every pair of agents at every timestep.

### Code layout

```
core/                 v1: pygame app with single-agent A*
main.py               v1 entry point
v2-cbs-robot/
  cbs_sim/
    cbs.py            high-level CBS and conflict detection
    astar.py          low-level space-time A* with constraints
    congestion.py     synthetic congestion field
    grid.py           grid, obstacles, neighbours
    api.py            in-memory REST-style API used by the UI
    render.py         draws the grid (shared by the app and the GIF script)
  app.py              Streamlit UI
  demo.py             headless example
  tests/              pytest suite (CBS, A*, maps, placement)
  scripts/            record_demo.py: re-records the README GIF
v3-live-replanning/
  planner/            CBS, LaCAM and the fallback chain
  engine/             replanning, execution, the planner process
  sim/                pygame simulator
  perception/         camera calibration, detection, the rendered table
  learn/              the learned model and its improvement loop
  robots/             protocol, reference firmware, fleet controller, simulated robots
  live/ sources/ world/   the camera loop and what connects it to the engine
  mapping/            in progress: a map from a phone carried through a room
  scripts/ tests/     tools, measurements and the test suite
```

## Known limitations

These are v2's. The [v3 README](v3-live-replanning/) lists its own.

- **The solver can give up.** CBS stops after 240 constraint-tree nodes or 3.5 seconds, and A* stops at a time horizon of `max(60, rows × cols)` steps. If no conflict-free set is found within those limits, the app reports "no plan" and the agents stay at their starts. This happens mostly with many agents on dense obstacle maps.
- **No optimality claim when congestion is on.** A* minimises path length plus the congestion penalty, but CBS ranks nodes by path length only. With congestion off, this is standard CBS on sum-of-costs.
- **The congestion "prediction" is synthetic.** It is a set of drifting Gaussian hotspots whose future positions are computed from a formula, not a learned model.
- **Some layouts have no solution.** Generated maps never contain sealed-off areas, so every goal can be reached. But robots can still block each other, for example two robots that must swap ends of a one-cell-wide corridor. The app checks for shared cells and walled-off goals before solving and reports them straight away. Anything else is left to CBS and its limits.
- **Agent priority has no effect on the result.** It only changes the order in which agents get their first independent plans.

## Background

This project began a few years ago as a university AI assignment: build a grid world with at least three robots, obstacles, and start and goal positions, then show the robots finding their way to their goals. I designed and built that first version (v1) entirely on my own: the pygame interface, the grid and agent model, and the A* planner. It's still one of the projects I'm proudest of.

v2 builds on it. I added Conflict-Based Search so the robots plan around each other instead of independently, plus a simulator for watching and inspecting the search. I used AI tools to help with parts of the v2 restructuring and visualisation.

v3 is the step towards the real world: replanning while robots move, with a camera as the map. I set the goals and made the design decisions, and AI tools did much of the implementation, checked by tests and measurements at every step.
