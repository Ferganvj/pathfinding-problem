"""Prediction on the camera path: a hand sweeps to and fro over the virtual table.

    python scripts/measure_hand.py [--layouts 12] [--speeds 1 2 4]

Runs the whole live loop (rendered frames, perception, tracking, planning) on a
fake clock, 14 s of sweeping per layout, with prediction off and on. The hand
covers about 3 × 4 of the table's 12 × 8 cells and doesn't stop for robots, which
get new goals all the time. Averages per run:

- replans: new plans, those for new goals included
- goals: new goals handed out after arriving
- stopped: robot-ticks the shield or the map sync stopped a robot
- under the hand: robot-frames a robot was in a cell the camera calls UNKNOWN
- speed: median speed the tracker measured, cells per second
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learn import one_thread  # noqa: E402

one_thread()

import numpy as np  # noqa: E402

FPS, START_S, SWEEP_S = 30, 2.0, 14.0


def run(job) -> dict:
    import cv2
    cv2.setNumThreads(1)                                    # the runs side by side already fill the processor
    seed, predict, speed = job
    from live.app import LiveApp, LiveSettings
    from perception.synth import Renderer, default_rig
    from sources.virtual import VirtualTable
    from world import UNKNOWN
    spec, cam, pose = default_rig()
    now = [0.0]
    table = VirtualTable(Renderer(spec, cam, pose, seed=3), clock=lambda: now[0])
    app = LiveApp(table, spec, cam, LiveSettings(robots=4, seed=seed, predict=predict), threaded=False,
                  clock=lambda: now[0])
    ok, why = app.capture_reference()
    assert ok, why
    out, speeds, first = dict(goals=0, under=0), [], 0
    span = spec.width_mm + 240                              # the hand leaves the table on both sides
    for _ in range(int((START_S + SWEEP_S) * FPS)):
        now[0] += 1 / FPS
        t = now[0] - START_S
        if t > 0:
            s = (t * speed * spec.cell_mm) % (2 * span)
            table.set_hand(min(s, 2 * span - s) - 120, spec.height_mm / 2 + 10 * np.sin(2 * t))
        else:
            first = app.engine.plan_version
        table.capture()
        goals = dict(app.engine.goals)
        app.update(now[0])
        if t > 0:
            out["goals"] += sum(goals[r] != app.engine.goals[r] for r in goals)
            unknown = set(app.snapshot.cells(UNKNOWN))
            out["under"] += sum(bool(cells & unknown) for cells in app.engine.occupied().values())
            speeds += [tr.speed for tr in app.sync.tracker.tracks if tr.moving]
    out.update(replans=app.engine.plan_version - first, stopped=sum(len(h.held) for h in app.engine.history),
               speed=float(np.median(speeds)) if speeds else 0.0, watchdog=app.engine.watchdog_trips)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", type=int, default=12)
    ap.add_argument("--speeds", type=float, nargs="+", default=[1.0, 2.0, 4.0], help="cells per second")
    args = ap.parse_args()
    print("hand  prediction  replans  goals  stopped  under the hand  speed")
    with ProcessPoolExecutor(max_workers=6) as ex:
        for speed in args.speeds:
            for predict in (False, True):
                rows = list(ex.map(run, [(s, predict, speed) for s in range(1, args.layouts + 1)]))
                mean = lambda k: sum(r[k] for r in rows) / len(rows)
                print(f"{speed:4.1f}  {'on' if predict else 'off':>10}  {mean('replans'):7.1f}  {mean('goals'):5.1f}  "
                      f"{mean('stopped'):7.1f}  {mean('under'):14.1f}  {mean('speed'):5.2f}", flush=True)


if __name__ == "__main__":
    main()
