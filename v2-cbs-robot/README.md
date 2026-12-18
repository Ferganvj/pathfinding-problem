# v2: CBS multi-agent path planning simulator

A Python simulator for multi-agent path planning using Conflict-Based Search (CBS) with a space-time A* low-level planner. It has a Streamlit UI and a headless demo script. The [main README](../README.md) explains how the algorithm works and lists known limitations.

## Run

Needs Python 3.10 or newer (tested with 3.12).

```bash
pip install -r requirements.txt
streamlit run app.py      # interactive UI
python demo.py            # headless: solve once and print the result
```

## Using the UI

- **Simulation:** Start/Pause, Reset, Solve, and step speed (50–950 ms).
- **Grid:** rows (8–28), columns (10–36), obstacle density (0–35 %), and a button to regenerate the world.
- **Congestion:** mode `off`, `static` or `predictive`, plus an avoidance weight (0–10) that sets how strongly A* avoids busy cells.
- **Agents:** shuffle starts and goals, add or remove agents.
- **Right panel:** solver log, the CBS constraint tree (each node's added constraint and cost), and a trace of internal API calls.
- **Metrics row:** total cost, constraint-tree nodes, conflicts resolved, compute time, makespan and A* expansions.

## Layout

```
cbs_sim/
  types.py        dataclasses: Cell, Agent, constraints, conflicts, CBS nodes, config
  grid.py         grid, seeded obstacle generation, 4-neighbour + wait moves
  astar.py        space-time A* with vertex/edge constraints and congestion cost
  cbs.py          high-level CBS: conflict detection, branching, budgets
  congestion.py   synthetic congestion field (drifting Gaussian hotspots)
  api.py          SimulatorAPI: in-memory REST-style router the UI calls
app.py            Streamlit UI
demo.py           headless example
```

## SimulatorAPI

`app.py` and `demo.py` don't change state directly. They call `api.request(method, path, body)`, which keeps the UI separate from the planner and logs every call.

| Method | Path | Effect |
|---|---|---|
| GET | `/state`, `/agents`, `/metrics`, `/solution`, `/congestion` | Read state |
| POST | `/plan` | Run CBS on the current agents |
| POST | `/agents`, `/agents/shuffle` | Add an agent / reseed all agents |
| POST | `/grid` | Regenerate obstacles and congestion |
| POST | `/sim/start`, `/sim/stop`, `/sim/reset`, `/sim/tick` | Control the animation |
| POST | `/predict` | Recompute the congestion field at the current tick |
| PUT | `/config`, `/agents/{id}` | Update settings or one agent |
| DELETE | `/agents/{id}` | Remove an agent |
