#!/usr/bin/env python3
"""How right is the map? Walks through the rendered flat, compared with the true room.

The cases run side by side; the table in docs/mapping.md comes from here.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from mapping.mapper import RoomMapper, score                      # noqa: E402
from mapping.room import Drift, RoomWalk, flat                    # noqa: E402

CASES = {"Exact depth and position": dict(noise=0),
         "Depth noise 1 %": {},
         "Depth noise 2 %": dict(noise=0.02),
         "+ a person walking ahead": dict(person=True),
         "+ height creeping 5 mm per m": dict(drift=Drift(rise_per_m=0.005)),
         "+ distances 4 % too long": dict(drift=Drift(scale=1.04)),
         "+ heading bending 0.1° per m": dict(drift=Drift(turn_deg_per_m=0.1)),
         "+ heading bending 0.3° per m": dict(drift=Drift(turn_deg_per_m=0.3))}
SEEDS = range(3)


def run(job):
    name, seed = job
    kw = dict(CASES[name])
    room = flat()
    if kw.pop("person", False):
        room.person = lambda t: (2.0 + 0.25 * t, 1.9) if 2 < t < 14 else None
    m = RoomMapper()
    for f in RoomWalk(room, seed=seed, **kw).frames():
        m.add(f)
    return name, score(m, room)


def main() -> None:
    jobs = [(n, s) for n in CASES for s in SEEDS]
    got = {n: [] for n in CASES}
    with ProcessPoolExecutor(max_workers=min(6, max(1, (os.cpu_count() or 2) // 2))) as pool:
        for name, r in pool.map(run, jobs):
            got[name].append(r)
    print(f"Mean of {len(SEEDS)} walks. In the flat: {got['Depth noise 1 %'][0]['truly_free']} free cells, "
          f"{got['Depth noise 1 %'][0]['truly_blocked']} with something in them.\n")
    print("| Walk | Called free, but something is there | Called blocked, but free | Free floor found |\n|---|---|---|---|")
    for n, rs in got.items():
        mean = lambda k: sum(r[k] for r in rs) / len(rs)
        print(f"| {n} | {mean('missed'):.1f} | {mean('false'):.0f} | {100 * mean('free_found') / mean('truly_free'):.0f} % |")


if __name__ == "__main__":
    main()
