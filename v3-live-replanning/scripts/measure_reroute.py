"""How long from the camera seeing a new box to a new plan, per replanning mode?

    python scripts/measure_reroute.py [--seconds 30] [--modes shared per-robot]

Runs the live loop in real time on the virtual table: four robots at 3–5 ticks per
cell, a 60 ms camera delay, the planner in its own process. Every 2.5 s a box lands on
some robot's route, a few cells ahead, and goes again 1.5 s later. Leave the machine
alone while it runs: other work shows up in the times.

- median, p95: capture of the frame that shows the box → new plan in force, ms
- waiting: seconds per robot and minute spent waiting at a cut for the new plan
- goals: goals reached per minute, all robots together
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learn import one_thread  # noqa: E402

one_thread()

import numpy as np  # noqa: E402

from engine.worker import PlannerWorker  # noqa: E402
from live.app import LiveApp, LiveSettings  # noqa: E402
from perception.synth import Renderer, default_rig  # noqa: E402
from sources.virtual import VirtualTable  # noqa: E402


def run(cut: str, eager: bool, seconds: float, seed: int = 1) -> dict:
    spec, cam, pose = default_rig()
    table = VirtualTable(Renderer(spec, cam, pose, seed=seed), fps=30, delay_s=0.06)
    rng = random.Random(seed)
    with PlannerWorker(budget_s=0.1) as worker:
        worker.wait_ready()
        app = LiveApp(table, spec, cam, LiveSettings(robots=4, seed=seed, cut=cut, eager=eager), planner=worker).start()
        try:
            time.sleep(0.5)
            ok, why = app.capture_reference()
            assert ok, why
            warm = time.monotonic() + 2.0
            while time.monotonic() < warm:
                app.update()
                time.sleep(0.004)
            app.latencies.clear()
            start, waited, goals = time.monotonic(), app.engine.waiting_ticks, 0
            drop, boxes, before, per = start, [], dict(app.engine.goals), []
            while (now := time.monotonic()) < start + seconds:
                if now >= drop:
                    drop = now + 2.5
                    eng = app.engine
                    ahead = [c for r, p in (eng.plan_paths or {}).items() for c in p[eng.progress[r] + 3:eng.progress[r] + 7]]
                    taken = {c for cells in eng.occupied().values() for c in cells} | set(eng.goals.values())
                    free = [c for c in ahead if c not in taken]
                    if free:
                        x, y = rng.choice(free)
                        xy = (x + 0.5) * spec.cell_mm, (y + 0.5) * spec.cell_mm
                        table.place_box(*xy, size=30)
                        boxes.append((now + 1.5, xy))
                while boxes and boxes[0][0] <= now:
                    table.remove_box_at(*boxes.pop(0)[1])
                app.update()
                goals += sum(before[r] != g for r, g in app.engine.goals.items())
                before = dict(app.engine.goals)
                if app.snapshot is not None and "total" in app.snapshot.timings:
                    per.append(app.snapshot.timings["total"])
                time.sleep(0.004)
            took = time.monotonic() - start
            ms = [1000 * v for v in app.latencies]
            return dict(median=float(np.median(ms)) if ms else float("nan"), p95=float(np.percentile(ms, 95)) if ms else float("nan"),
                        n=len(ms), waiting=(app.engine.waiting_ticks - waited) * 0.1 / 4 * 60 / took, goals=goals * 60 / took,
                        perception=1000 * float(np.median(per)))
        finally:
            app.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--modes", nargs="+", default=["shared", "per-robot"], choices=["shared", "per-robot"])
    args = ap.parse_args()
    print("cut        eager  median ms  p95 ms  reroutes  waiting s  goals/min  perception ms", flush=True)
    for cut in args.modes:
        for eager in (False, True):
            r = run(cut, eager, args.seconds)
            print(f"{cut:9s}  {'yes' if eager else 'no':>5}  {r['median']:9.0f}  {r['p95']:6.0f}  {r['n']:8d}  "
                  f"{r['waiting']:9.1f}  {r['goals']:9.0f}  {r['perception']:13.0f}", flush=True)


if __name__ == "__main__":
    main()
