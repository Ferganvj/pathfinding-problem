"""How perception copes with each realism effect (perception/synth.py `Realism`).

    python scripts/realism_report.py [--settings reference all ...] [--effects shadows uneven ...]

Renders the scripted session (perception/scenario.py) once per effect and box
colour, runs perception over it with each perception setting, and scores every
frame against the truth. Perception settings (perception/pipeline.py DetectParams):
reference (all options off), local, shadows, edges, retry (one option each), all
(those four together), model (those four plus the learned floor model).

- missed: obstacle cells reported FREE (frame × cell). This must stay 0: a missed
  obstacle is what a robot could drive into.
- false: free cells reported BLOCKED (frame × cell). These only cost detours.
- dropped: robot markers not detected, as a share of robot-frames.
- ms: perception time per frame (median). Measure it with --jobs 1: runs side by
  side slow each other down.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learn import one_thread  # noqa: E402

one_thread()

import numpy as np  # noqa: E402

from perception.pipeline import DetectParams  # noqa: E402
from perception.scenario import COLOURS, score_session, table_session  # noqa: E402
from perception.synth import Realism, Renderer, default_rig  # noqa: E402

EFFECTS = {
    "none": Realism(),
    "shadows": Realism(shadows=0.35),
    "uneven": Realism(uneven=0.2),
    "drift": Realism(uneven=0.2, drift_s=6.0),        # the bright patch crosses the table during the clip
    "flicker": Realism(flicker=0.03),
    "blur": Realism(blur_px=1.0),
    "jpeg": Realism(jpeg=60),
    "phone": Realism.preset("phone"),
    "harsh": Realism.preset("harsh"),
}


SETTINGS = {
    "reference": {},
    "local": {"lighting": "local"},
    "shadows": {"robot_shadows": True},
    "edges": {"edges": True},
    "retry": {"marker_retry": True},
    "all": {"lighting": "local", "robot_shadows": True, "edges": True, "marker_retry": True},
    "model": {"lighting": "local", "robot_shadows": True, "edges": True, "marker_retry": True, "learned": True},
}


def run(effect: str, colours: str, setting: str):
    rig = default_rig()
    rend = Renderer(*rig, seed=3, realism=EFFECTS[effect])
    truth = table_session(colours)
    frames = [rend.render(t.scene) for t in truth]
    model = None
    if setting == "model":
        from learn.model import FloorModel
        from learn.registry import BASE
        model = FloorModel.load(BASE)
    rep = score_session(truth, frames, params=replace(DetectParams(), **SETTINGS[setting]), rig=rig, model=model)
    return dict(missed=len(rep["missed"]), false=len(rep["false"]),
                dropped=len(rep["dropped"]) / max(rep["robot_frames"], 1),
                ms=float(np.median(rep["times"])) * 1000, report=rep)


def _job(job):
    return job, run(*job)


def _alone(jobs: int) -> None:
    import cv2
    if jobs > 1:
        cv2.setNumThreads(1)                                # the runs already keep the processor busy


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--effects", nargs="+", default=list(EFFECTS), choices=list(EFFECTS))
    ap.add_argument("--colours", nargs="+", default=list(COLOURS), choices=list(COLOURS))
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--jobs", type=int, default=6, help="runs side by side")
    args = ap.parse_args(argv)
    print(f"{'effect':10s} {'boxes':11s} {'perception':10s} {'missed':>7s} {'false':>7s} {'dropped':>8s} {'ms':>6s}")
    jobs = [(e, c, k) for e in args.effects for c in args.colours for k in args.settings]
    with ProcessPoolExecutor(args.jobs, initializer=_alone, initargs=(args.jobs,)) as ex:
        for (effect, colours, setting), r in ex.map(_job, jobs):
            print(f"{effect:10s} {colours:11s} {setting:10s} {r['missed']:7d} {r['false']:7d} "
                  f"{r['dropped']:8.1%} {r['ms']:6.1f}", flush=True)


if __name__ == "__main__":
    main()
