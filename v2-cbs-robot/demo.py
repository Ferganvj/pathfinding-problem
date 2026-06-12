"""Headless demo — exercise the SimulatorAPI with no UI.

Run with:
    python demo.py
"""
from cbs_sim.api import SimulatorAPI


def main() -> None:
    api = SimulatorAPI()

    print(f"Booted: {api.config.cols}x{api.config.rows} grid, {len(api.agents)} agents")
    for a in api.agents:
        print(f"  {a.id}  start=({a.start.x},{a.start.y})  goal=({a.goal.x},{a.goal.y})")

    print("\nPlanning...")
    res = api.request("POST", "/plan")
    plan = res.data
    if plan is None or plan.solution is None:
        print("No solution within budget.")
        return

    m = api.metrics
    print(
        f"\nSolved in {m.computation_ms:.1f} ms"
        f"  cost={m.total_cost:.1f}  CT nodes={m.ct_nodes_expanded}"
        f"  conflicts={m.conflicts_resolved}/{m.conflicts_detected}"
        f"  makespan={m.makespan}  flowtime={m.flowtime}"
    )

    print("\nFirst few steps per agent:")
    for aid, path in plan.solution.items():
        head = ", ".join(f"({c.x},{c.y})" for c in path[:6])
        suffix = " ..." if len(path) > 6 else ""
        print(f"  {aid}: {head}{suffix}  (len={len(path)})")

    print("\nSimulating 5 ticks:")
    for _ in range(5):
        api.request("POST", "/sim/tick")
        positions = ", ".join(
            f"{a.id}@({plan.solution[a.id][min(api.tick, len(plan.solution[a.id]) - 1)].x},"
            f"{plan.solution[a.id][min(api.tick, len(plan.solution[a.id]) - 1)].y})"
            for a in api.agents
        )
        print(f"  t={api.tick}: {positions}")

    print("\nLast 6 log entries:")
    for entry in api.logs[-6:]:
        print(f"  [{entry.level}] {entry.message}")


if __name__ == "__main__":
    main()
