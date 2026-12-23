"""What does prediction buy? Robots making one trip each while a person walks back and forth.

    python scripts/measure_crossings.py [--layouts 100] [--delay 0 1 2] [--step-ticks 4]

The same layouts, robots and person with prediction off and on. Every robot gets
one goal, so every replan after the first plan is caused by the person. The
planner is limited by search nodes, not time, and its answers land a fixed number
of ticks after they are asked for (`--delay`; one tick is 0.1 s), so results repeat
exactly on any machine. Averages per run (until every robot has arrived):

- replans: new plans after the first one
- holds: robot-ticks the shield stopped a robot about to enter the person's cell
- standing: robot-ticks a robot stood still away from its goal
- in the way: ticks the person had to wait for a robot to clear their next cell
- ticks: until the last robot arrives
- closest: smallest distance between a moving robot and the person over all runs,
  centre to centre, in cells
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from engine import deterministic_planner  # noqa: E402
from sim.app import Settings, SimApp  # noqa: E402

LIMIT = 1500                       # ticks after which a run counts as not finished


class DelayedPlanner:
    """Plans at once, hands the result over `delay` ticks later, like a planner in another process."""

    def __init__(self, delay: int):
        self.plan, self.delay, self.job, self.ready = deterministic_planner(2000), delay, None, None

    def submit(self, job_id, grid, agents):
        self.job, self.ready = (job_id, self.plan(grid, agents, None)[0]), None

    def poll(self, tick):
        if self.job is None:
            return None
        if self.ready is None:
            self.ready = tick + self.delay
        if tick < self.ready:
            return None
        job, self.job = self.job, None
        return job


def run(seed: int, predict: bool, delay: int = 1, step_ticks: int = 4, robots: int = 8, density: float = 0.10,
        margin: int = 0) -> dict:
    app = SimApp(Settings(seed=seed, robots=robots, density=density, person=True, person_step_ticks=step_ticks,
                          predict=predict, person_margin=margin), planner=DelayedPlanner(delay) if delay else None)
    eng = app.engine
    out = dict(holds=0, standing=0, closest=math.inf, entered=0)
    for t in range(LIMIT):
        app.service()
        before = dict(eng.moving)
        app.step()
        out["holds"] += len(eng.history[-1].held)
        taken = app.person.cells()
        out["entered"] += sum(m[2] in taken for r, m in eng.moving.items() if r not in before)
        out["standing"] += sum(r not in eng.moving and eng.pos[r] != eng.goals[r] for r in app.ids)
        px, py = app.person_xy()
        for r in eng.moving:
            x, y = app.robot_xy(r)
            out["closest"] = min(out["closest"], math.hypot(x - px, y - py))
        if eng.arrived:
            break
    out.update(ticks=t + 1, arrived=eng.arrived, replans=eng.plan_version - 1, person_waits=app.person.waited,
               watchdog=eng.watchdog_trips, rejected=eng.rejected_plans)
    return out


def _job(a):
    return run(*a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", type=int, default=100)
    ap.add_argument("--delay", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--step-ticks", type=int, nargs="+", default=[4], help="ticks the person takes per cell")
    ap.add_argument("--robots", type=int, default=8)
    ap.add_argument("--density", type=float, default=0.10)
    ap.add_argument("--margin", type=int, default=0)
    args = ap.parse_args()
    print(f"{args.layouts} layouts, {args.robots} robots on 22 × 14, {args.density:.0%} walls, margin {args.margin}")
    print("person  delay  prediction  replans  holds  standing  in the way  ticks  closest  unfinished  entered")
    with ProcessPoolExecutor() as ex:
        for step in args.step_ticks:
            for delay in args.delay:
                for predict in (False, True):
                    rows = list(ex.map(_job, [(s, predict, delay, step, args.robots, args.density, args.margin)
                                              for s in range(1, args.layouts + 1)]))
                    mean = lambda k: sum(r[k] for r in rows) / len(rows)
                    print(f"{step:6d}  {delay:5d}  {'on' if predict else 'off':>10}  {mean('replans'):7.2f}  "
                          f"{mean('holds'):5.2f}  {mean('standing'):8.1f}  {mean('person_waits'):10.2f}  "
                          f"{mean('ticks'):5.1f}  {min(r['closest'] for r in rows):7.2f}  "
                          f"{sum(not r['arrived'] for r in rows):10d}  {sum(r['entered'] for r in rows):7d}", flush=True)


if __name__ == "__main__":
    main()
