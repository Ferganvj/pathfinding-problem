# CBS Multi-Agent Pathfinding Simulator - v2 - Evolution Marker

An interactive browser-based simulator for multi-agent pathfinding using
**Conflict-Based Search (CBS)** with an A* low-level planner. Includes a
live animated grid, dynamic congestion heatmap (mock predictive model),
real-time metrics, and a CBS constraint-tree log viewer.

## What it does

- Place multiple agents on a grid and plan collision-free paths with CBS
- Watch agents move in real time, stepping through their planned paths
- See a predictive congestion heatmap update as the simulation ticks
- Inspect CT (constraint tree) nodes, A* expansions, and conflict counts
- Tune grid size, obstacle density, agent count, speeds, and congestion mode
  from a live config panel

## Tech stack

| Layer | Choice |
|---|---|
| Monorepo | pnpm workspaces |
| Runtime | Node.js 24 |
| Language | TypeScript 5.9 |
| UI framework | React 19 + Vite 7 |
| Styling | Tailwind CSS v4 + shadcn/ui |
| Animation | Framer Motion |

The simulator is a **frontend-only** app. All planning runs in-browser via a
`SimulatorAPI` class that mimics a REST interface — no backend required.

## Prerequisites

| Tool | Minimum version | Check |
|---|---|---|
| Node.js | 24 | `node -v` |
| pnpm | 9 | `pnpm -v` |

Install pnpm if you do not have it:

```bash
npm install -g pnpm
```

## Getting started

### 1. Clone the repo

```bash
git clone <repo-url>
cd <repo-folder>
```

### 2. Install dependencies

```bash
pnpm install
```

This installs all workspace packages in one go.

### 3. Start the dev server

```bash
pnpm --filter @workspace/cbs-simulator run dev
```

Open your browser at **http://localhost:5173** (Vite will print the exact URL).

The page hot-reloads on every file save.

## Project layout

```
.
├── artifacts/
│   └── cbs-simulator/          # The web app
│       ├── src/
│       │   ├── lib/
│       │   │   ├── api.ts          # SimulatorAPI — in-memory REST router
│       │   │   ├── cbs.ts          # Conflict-Based Search (high-level)
│       │   │   ├── astar.ts        # A* (low-level, space-time)
│       │   │   ├── congestion.ts   # Predictive congestion model
│       │   │   ├── grid.ts         # Grid model + RNG
│       │   │   └── types.ts        # Shared types
│       │   ├── components/
│       │   │   ├── ConfigPanel.tsx     # Left panel — grid / agent controls
│       │   │   ├── SimCanvas.tsx       # Centre — animated grid + heatmap
│       │   │   ├── MetricsPanel.tsx    # Right panel — metrics
│       │   │   ├── LogsPanel.tsx       # Right panel — logs / CT tree / API
│       │   │   └── ui/                 # shadcn/ui primitives
│       │   └── App.tsx
│       ├── vite.config.ts
│       └── package.json
├── lib/                        # Shared workspace libraries
├── pnpm-workspace.yaml
└── package.json                # Root orchestration scripts
```

## Available scripts

Run from the repo root:

```bash
# Type-check every workspace package
pnpm run typecheck

# Build all packages (typecheck + Vite build)
pnpm run build

# Start just the simulator dev server
pnpm --filter @workspace/cbs-simulator run dev

# Production preview (after build)
pnpm --filter @workspace/cbs-simulator run serve
```

## Using the simulator

1. **Config panel (left)** — set grid dimensions, number of agents, obstacle
   density, simulation speed, and congestion mode, then click **Shuffle
   Agents** to randomise start/goal positions.
2. **Plan** — click **Plan** to run CBS. A solution appears in under a second
   for typical configs.
3. **Run** — click **Play** to animate. Agents move along their planned paths;
   the congestion heatmap updates every few ticks (in predictive mode).
4. **Inspect** — the right panel shows live metrics (cost, makespan, CT nodes,
   A* expansions) and tabbed logs: raw event log, CT tree view, and the
   internal API call trace.

## Configuration knobs

| Setting | What it controls |
|---|---|
| Grid size | Rows × columns (4–40 each) |
| Agents | How many agents to place (1–10) |
| Obstacle density | Fraction of cells blocked (0–35 %) |
| Simulation speed | Tick interval in ms |
| Congestion mode | `off`, `static`, `predictive` |
| Congestion weight | How strongly A* penalises congested cells |

## Python port

A standalone Python port (console + Streamlit UI) is available in
`exports/cbs_sim_python.zip`. See the `README.md` inside the archive for
setup and usage instructions — it requires Python 3.10+ and no browser.

## Algorithm overview

### Low-level — A* in space-time

Each agent is planned individually with A* over `(cell, time)` states. The
heuristic is Manhattan distance to the goal. Two types of constraints
restrict the search:

- **Vertex constraint** — agent `i` may not occupy cell `c` at time `t`
- **Edge constraint** — agent `i` may not move from `c1` to `c2` between
  `t` and `t+1` (prevents swap collisions)

Congestion cost is added to `g` at each step:
`g += 1 + congestion_at(cell, t) * weight`

### High-level — Conflict-Based Search

CBS maintains a constraint tree (CT). Each CT node holds a set of
constraints and the paths planned under them. The algorithm:

1. Build the root node — plan each agent independently with no constraints.
2. Find the **first** conflict (vertex or edge) among all planned paths.
3. If none — done.
4. Branch: create two child nodes, one adding a constraint on each agent
   involved in the conflict. Re-plan only the constrained agent.
5. Expand the lowest-cost open node and repeat.

CBS is optimal and complete for the given cost function.

## Troubleshooting

**Blank page / can't connect**

Make sure the dev server printed `Local: http://localhost:5173` and that
port 5173 is not in use by another process.

**`pnpm: command not found`**

Install pnpm: `npm install -g pnpm`

**`ERR_MODULE_NOT_FOUND` after pulling new commits**

Re-run `pnpm install` — a new dependency may have been added.

**Solver returns no solution**

Reduce agent count or obstacle density. CBS can time out on very congested
grids (more than ~8 agents with dense obstacles).

## License

MIT
