"""One full turn of the self-improvement loop, start to finish, on the virtual table.

    python scripts/improve_demo.py [--dir data/learn-demo]

1. A first model is trained that has never seen a shadow, blur or compression.
2. The live loop runs on a table seen through a phone-like stream, where boxes come
   and go. It saves the frames the model finds hard, and by itself retrains, tests,
   tries out and switches to a new model.
3. Both models are scored on sealed sessions neither has seen (if
   scripts/train_floor.py has rendered them).
4. A deliberately damaged model is put through the same gate, which must refuse it.

Takes about three minutes. Smaller training runs than the real loop's defaults.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learn import one_thread  # noqa: E402

one_thread()

import numpy as np  # noqa: E402

from learn.data import KINDS, Frames, make_frames, random_scene, training_tiles  # noqa: E402
from learn.evaluate import report, table  # noqa: E402
from learn.gate import compare  # noqa: E402
from learn.improve import ImproveSettings, base_files, train_model  # noqa: E402
from learn.registry import Registry  # noqa: E402

KNOWN = ("clean", "drift")                                  # what the first model learns from
SETTINGS = ImproveSettings(min_new=120, trial_frames=60, watch_frames=60, members=3, epochs=8, base_tiles=250_000,
                           gate_sessions=90, gate_frames=4, workers=8)


def damaged(model):
    """A model that calls everything floor, and is sure of it."""
    for net in model.nets:
        w, b = net[-1]
        net[-1] = (w * 0.05, b - 12)
    model.clear_below = 0.5
    return model


def first_model(root: Path) -> Registry:
    root.mkdir(parents=True)
    tiles, calib = base_files(root)
    data = make_frames(500_000, 60, KNOWN, workers=SETTINGS.workers)
    x, y = training_tiles(data, 500)
    np.savez(tiles, x=x.astype(np.float16), y=y.astype(np.int8), digest=data.digest())
    make_frames(510_000, 75, KNOWN, frames=4, workers=SETTINGS.workers).save(calib)
    model, _ = train_model(root, SETTINGS, 0, [])
    registry = Registry(root / "models", base=None)
    registry.promote(registry.add(model), "first model: never saw a shadow, blur or compression")
    return registry


def use_it(root: Path, minutes: float = 10.0):
    """The live app on a phone-like view of a busy table, stepped on a fake clock."""
    from live.app import LiveApp, LiveSettings
    from perception.synth import Realism, Renderer, Scene, default_rig
    from sources.virtual import VirtualTable
    now, rng = [1000.0], np.random.default_rng(5)
    spec, cam, pose = default_rig()
    vt = VirtualTable(Renderer(spec, cam, pose, seed=9, realism=Realism.preset("phone")), clock=lambda: now[0])
    app = LiveApp(vt, spec, cam, LiveSettings(robots=2, improve_dir=str(root), improve=SETTINGS), threaded=False,
                  clock=lambda: now[0])
    ok, why = app.capture_reference()
    assert ok, why
    frame, end = 0, now[0] + 60 * minutes
    app.improver.say = lambda text: print(f"   [{now[0] - 1000:4.0f} s of use] {text}", flush=True)
    try:
        while now[0] < end:
            now[0] += 0.2
            if frame % 6 == 0:                              # someone rearranges the table every 1.2 s
                vt.scene = random_scene(rng, "mixed", spec)
            vt.capture()
            app.update(now[0])
            frame += 1
            while app.improver.proc is not None:            # let the training finish before using more time
                time.sleep(0.2)
                app.improver._training()
            if app.improver.last_result and not app.improver.trial and not app.improver.watch:
                break
    finally:
        app.stop()
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "data" / "learn-demo"))
    args = ap.parse_args()
    root, t0 = Path(args.dir), time.time()
    if root.exists():
        if not (root / "models" / "state.json").exists() and any(root.iterdir()):
            raise SystemExit(f"{root} holds something else: choose another --dir")
        shutil.rmtree(root)
    print("1. First model", flush=True)
    registry = first_model(root)
    first = registry.live
    print("2. In use, through a phone-like stream", flush=True)
    app = use_it(root)
    result = app.improver.last_result or {}
    print(f"   cycle: {result.get('cases')} cases, {result.get('seconds')} s; live now: {registry.live}")
    for line in result.get("reasons", [result.get("error", "")]):
        print("   -", line)
    sealed = ROOT / "data" / "learn" / "sealed.npz"
    if sealed.exists():
        print("3. On sealed sessions")
        test = Frames.load(sealed)
        test = test.pick(np.arange(0, len(test), 2))
        print(table({f"{first} (first)": report(registry.load(first), test),
                     f"{registry.live} (now)": report(registry.load(), test)}))
    print("4. A damaged model at the gate", flush=True)
    fresh = make_frames(520_000, 36, KINDS, frames=4, workers=SETTINGS.workers)
    verdict = compare(damaged(registry.load()), registry.load(), fresh)
    print("  ", "ACCEPTED (wrong!)" if verdict.accepted else "refused:", "; ".join(verdict.reasons[:3]))
    assert not verdict.accepted
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
