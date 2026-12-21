"""Glass-to-glass latency: how long the camera takes to show a change.

A window flips a large patch between black and white at random intervals and
notes when each flip was drawn. The camera, pointed at the screen, reports the
brightness of every frame with the time it arrived. The latency of a flip is the
time from the flip to the first frame that has crossed halfway to the new level.

It includes the monitor's own delay, so it is an upper bound on the camera's
exposure, transfer and driver buffering: the part of the loop the rendered tests
can't measure.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def flash_latencies(flips: Sequence[Tuple[float, int]], samples: Sequence[Tuple[float, float]],
                    max_s: float = 1.0) -> List[float]:
    """`flips`: (time, 0 or 1) per flip; `samples`: (frame time, brightness). Returns one latency per detected flip."""
    if len(samples) < 4 or not flips:
        return []
    ts = np.array([t for t, _ in samples])
    vs = np.array([v for _, v in samples], float)
    lo, hi = np.percentile(vs, 5), np.percentile(vs, 95)
    if hi - lo < 10:                                   # the camera never saw the patch change
        return []
    mid = (lo + hi) / 2
    out = []
    for i, (tf, level) in enumerate(flips):
        nxt = flips[i + 1][0] if i + 1 < len(flips) else tf + max_s
        window = (ts > tf) & (ts <= min(nxt, tf) + max_s)
        idx = np.nonzero(window & ((vs > mid) if level else (vs < mid)))[0]
        if len(idx):
            out.append(float(ts[idx[0]] - tf))
    return out


def summary(lat: Sequence[float]) -> str:
    if not lat:
        return "no flips seen: is the camera pointed at the white/black patch?"
    a = np.array(lat) * 1000
    return f"{len(a)} flips: median {np.median(a):.0f} ms, p95 {np.percentile(a, 95):.0f} ms, max {a.max():.0f} ms"
