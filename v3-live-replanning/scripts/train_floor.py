"""Train the floor model that ships with v3, and score it on sealed test sessions.

    python scripts/train_floor.py            # renders the data if needed (a few minutes), trains, reports
    python scripts/train_floor.py --report   # only score the shipped model

Data goes to data/learn/ (ignored by git); the model to learn/base/. The sealed
test sessions are used for this report only: neither training, nor calibration, nor
the self-improvement loop's gate ever sees them.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learn import one_thread  # noqa: E402

one_thread()

from learn.data import KINDS, Frames, make_frames  # noqa: E402
from learn.evaluate import report, table  # noqa: E402
from learn.improve import ImproveSettings, build_base, train_model  # noqa: E402
from learn.model import FloorModel  # noqa: E402
from learn.registry import BASE  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data" / "learn"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    root = Path(args.data)
    if not args.report:
        t = time.time()
        build_base(root, workers=args.workers)
        print(f"data ready ({time.time() - t:.0f} s)", flush=True)
        t = time.time()
        model, _ = train_model(root, ImproveSettings(), 0, [])
        model.save(BASE)
        print(f"trained in {time.time() - t:.0f} s -> {BASE} ({BASE.stat().st_size // 1024} KB)", flush=True)
    sealed = root / "sealed.npz"
    if not sealed.exists():
        make_frames(30_000, 165, KINDS, workers=args.workers).save(sealed)
    test, model = Frames.load(sealed), FloorModel.load(BASE)
    scores = {"classical": report(None, test), "with model": report(model, test)}
    print(table(scores))
    for name, r in scores.items():
        a = r["all"]
        print(f"{name}: missed {100 * a['missed']:.2f} % (95 % interval {100 * a['missed_ci'][0]:.2f}–{100 * a['missed_ci'][1]:.2f}), "
              f"false {100 * a['false']:.2f} % ({100 * a['false_ci'][0]:.2f}–{100 * a['false_ci'][1]:.2f}), {a['sessions']} sessions")


if __name__ == "__main__":
    main()
