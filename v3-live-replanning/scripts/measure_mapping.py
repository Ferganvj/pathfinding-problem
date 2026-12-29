#!/usr/bin/env python3
"""How right is the map? Rendered walks, compared with what is really there.

    python scripts/measure_mapping.py            # the flat
    python scripts/measure_mapping.py --street   # a pavement beside a road, indoor and outdoor settings

The cases run side by side; the tables in docs/mapping.md come from here.
"""
import argparse
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np                                                # noqa: E402

from mapping.mapper import MapperParams, RoomMapper, around, outdoors, score   # noqa: E402
from mapping.room import STREET_WALK, Drift, RoomWalk, flat, street   # noqa: E402
from world import FREE                                            # noqa: E402

CASES = {"Exact depth and position": dict(noise=0),
         "Depth noise 1 %": {},
         "Depth noise 2 %": dict(noise=0.02),
         "+ a person walking ahead": dict(person=True),
         "+ height creeping 5 mm per m": dict(drift=Drift(rise_per_m=0.005)),
         "+ distances 4 % too long": dict(drift=Drift(scale=1.04)),
         "+ heading bending 0.1° per m": dict(drift=Drift(turn_deg_per_m=0.1)),
         "+ heading bending 0.3° per m": dict(drift=Drift(turn_deg_per_m=0.3))}
STREETS = [(hill, kind) for kind in ("outdoor", "indoor") for hill in (0.0, 0.05, 0.08)]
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


def run_street(job):
    (hill, kind), seed = job
    walk = RoomWalk(street(), path=STREET_WALK, noise=0.02, drift=Drift(hill=hill), seed=seed)
    m = RoomMapper(outdoors() if kind == "outdoor" else MapperParams(),
                   around(np.array([walk.told_pose(i)[1] for i in range(len(walk))])))
    for f in walk.frames():
        m.add(f)
    states, level = m.states(), np.cos(np.arctan(hill))
    road = [states[m.cell_of(x, z * level)[::-1]] == FREE for x in np.arange(3.0, 5, 0.25) for z in np.arange(1, 22, 0.25)]
    return (hill, kind), {**score(m, walk.room), "road": sum(road), "looked": len(road)}


def main_street(pool) -> None:
    got = {}
    for name, r in pool.map(run_street, [(c, s) for c in STREETS for s in SEEDS]):
        got.setdefault(name, []).append(r)
    r = got[0.0, "outdoor"][0]
    print(f"Mean of {len(SEEDS)} walks. On the level street: {r['truly_free']} free cells, {r['truly_blocked']} with something "
          f"in them, {r['looked']} road cells checked.\n")
    print("| Slope | Settings | Called free, but something is there | Road cells called free | Free floor found |\n|---|---|---|---|---|")
    for (hill, kind), rs in got.items():
        mean = lambda k: sum(r[k] for r in rs) / len(rs)
        print(f"| {100 * hill:.0f} % | {kind} | {mean('missed'):.0f} | {mean('road'):.0f} | "
              f"{100 * mean('free_found') / mean('truly_free'):.0f} % |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--street", action="store_true")
    if ap.parse_args().street:
        with ProcessPoolExecutor(max_workers=min(6, max(1, (os.cpu_count() or 2) // 2))) as pool:
            return main_street(pool)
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
