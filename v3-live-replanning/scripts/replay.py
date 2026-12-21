"""Run recorded frames through perception and the live engine, and measure latency.

    python scripts/replay.py --synthetic                         # the rendered test session
    python scripts/replay.py clip.avi --camera camera.json --table table.json --reference reference.png \\
        --robots "0,4>11,4; 5,0>5,7"

Robots are virtual: give each as start>goal in cells. Without --reference, the
first --reference-frames frames must show the empty table. Prints the time each
stage takes per frame, and how long the map takes to reflect each placed or
removed box (synthetic session only, where the truth is known).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from engine import default_planner
from engine.live import LiveEngine
from perception.pipeline import Perception
from perception.rig import CameraModel, TableSpec
from world import BLOCKED, FREE, UNKNOWN
from world.loop import run_loop
from world.sync import MapSync

SYNTH_ROBOTS = "0,4>11,4; 5,0>5,7; 11,7>0,6"


def parse_robots(text: str):
    robots, goals = {}, {}
    for i, part in enumerate(p for p in text.split(";") if p.strip()):
        a, b = part.split(">")
        robots[f"A{i + 1}"] = tuple(int(v) for v in a.split(","))
        goals[f"A{i + 1}"] = tuple(int(v) for v in b.split(","))
    return robots, goals


def pct(xs, q):
    return float(np.percentile(xs, q)) * 1000 if len(xs) else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", nargs="?", help="video file or folder of images")
    ap.add_argument("--synthetic", action="store_true", help="use the rendered test session instead of a clip")
    ap.add_argument("--camera", help="camera.json from scripts/calibrate.py")
    ap.add_argument("--table", help="table.json (default: the 12×8 example rig)")
    ap.add_argument("--reference", help="reference.png of the empty table (top-down)")
    ap.add_argument("--reference-frames", type=int, default=10)
    ap.add_argument("--robots", default=SYNTH_ROBOTS, help='virtual robots, "x,y>x,y; ..." in cells')
    ap.add_argument("--budget-ms", type=float, default=100.0)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args(argv)

    truth = None
    if args.synthetic:
        from perception.scenario import FPS, REFERENCE_FRAMES, box_cells, table_session
        from perception.synth import Renderer, default_rig
        spec, cam, pose = default_rig()
        truth = table_session()
        renderer = Renderer(spec, cam, pose, seed=3)
        frames = [(t.t, renderer.render(t.scene)) for t in truth]
        n_ref = REFERENCE_FRAMES
    else:
        if not args.clip or not args.camera:
            ap.error("give a clip and --camera, or --synthetic")
        from sources.replay import ReplaySource
        spec = TableSpec.load(args.table) if args.table else TableSpec()
        cam = CameraModel.load(args.camera)
        frames = list(ReplaySource(args.clip, fps=args.fps))
        n_ref = 0 if args.reference else args.reference_frames

    per = Perception(spec, cam)
    if args.reference:
        img = cv2.imread(args.reference, cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"can't read {args.reference}")
        # the pose is needed before any frame can be processed; take it from the first frame
        per.tracker.update(per.markers(frames[0][1])[0])
        per.set_reference_image(img)
    else:
        ok, why = per.capture_reference([f for _, f in frames[:n_ref]])
        print(why)
        if not ok:
            sys.exit(1)

    robots, goals = parse_robots(args.robots)
    eng = LiveEngine(spec.rows, spec.cols, set(), robots, goals, planner=default_planner(args.budget_ms / 1000))
    sync = MapSync(eng)
    stages = {}
    loop_total, tick_times = [], []
    first_blocked = {}
    for step in run_loop(frames[n_ref:], per, eng, sync):
        for k, v in step.snapshot.timings.items():
            stages.setdefault(k, []).append(v)
        loop_total.append(step.timings["total"])
        if step.ticked:
            tick_times.append(step.timings["tick"])
        if truth is not None:
            f = step.snapshot.frame + n_ref - 1
            for b in truth[f].resting:
                foot, _ = box_cells(spec, pose, b)
                cells = list(zip(*np.nonzero(foot >= 0.10)))
                key = (b.x0, b.y0)
                if key not in first_blocked and all(step.snapshot.states[y, x] == BLOCKED for y, x in cells):
                    first_blocked[key] = f
    print(f"\nframes: {len(loop_total)}  engine ticks: {len(tick_times)}  robots arrived: {eng.arrived}")
    print("per frame, ms        median    p95    max")
    for k in ("markers", "pose", "robots", "rectify", "cells", "total"):
        if k in stages:
            v = stages[k]
            print(f"  perception {k:<8} {pct(v, 50):6.1f} {pct(v, 95):6.1f} {max(v) * 1000:6.1f}")
    print(f"  engine tick         {pct(tick_times, 50):6.1f} {pct(tick_times, 95):6.1f} {max(tick_times) * 1000:6.1f}")
    print(f"  whole loop          {pct(loop_total, 50):6.1f} {pct(loop_total, 95):6.1f} {max(loop_total) * 1000:6.1f}")
    if truth is not None:
        print("\nbox placed → its cells BLOCKED")
        placed = {}
        for t in truth:
            for b in t.resting:
                placed.setdefault((b.x0, b.y0), t.frame)
        for key, f0 in placed.items():
            f1 = first_blocked.get(key)
            if f1 is None:
                print(f"  box at {key}: never fully blocked")
            else:
                print(f"  box at {key}: placed frame {f0}, blocked frame {f1}: {f1 - f0} frames ({(f1 - f0) / args.fps * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
