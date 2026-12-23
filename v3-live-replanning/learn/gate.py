"""May a new model replace the live one?

Both are scored on the same labelled frames, from sessions neither has been trained
or tuned on; every cycle renders fresh ones, so repeated tries can't wear the test
out. Differences are paired by session, and their uncertainty comes from resampling
sessions. All of these must hold:

1. No slice misses more obstacles: not significantly, and not by more than
   `SLICE_SLACK` even if that could be chance.
2. Over everything, misses don't go up by more than `MISS_SLACK`, nor false blocks
   by more than `FALSE_SLACK`.
3. It is better at something: misses or false blocks go down significantly overall
   or on the cases collected live.
4. The scripted sessions are flawless: no obstacle reported free, no robot without a
   marker on a free cell (`regression`).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .data import Frames
from .evaluate import blocked_cells, per_session

SLICE_SLACK, MISS_SLACK, FALSE_SLACK = 0.005, 0.001, 0.003
REGRESSION = (("none", "table-like"), ("phone", "cardboard"), ("harsh", "grey"))


@dataclass
class Verdict:
    accepted: bool
    reasons: List[str]
    slices: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def __str__(self):
        return ("accepted: " if self.accepted else "rejected: ") + "; ".join(self.reasons)


def _paired(new: np.ndarray, old: np.ndarray, a: int, b: int, rng, rounds: int = 2000):
    """Rate difference new - old, with a 95 % interval over sessions."""
    n = len(new)
    diff = lambda i: (new[i, a].sum(-1) - old[i, a].sum(-1)) / np.maximum(old[i, b].sum(-1), 1)
    pick = rng.integers(0, n, (rounds, n))
    lo, hi = np.percentile(diff(pick), [2.5, 97.5])
    return float(diff(np.arange(n))), float(lo), float(hi)


def compare(new, old, frames: Frames, regression: Optional[Callable] = None, seed: int = 0) -> Verdict:
    """`new` against `old` (a FloorModel, or None for the classical pipeline alone)."""
    rng = np.random.default_rng(seed)
    bn, bo = blocked_cells(new, frames), blocked_cells(old, frames)
    slices, bad, better = {}, [], []
    for kind in ["all"] + sorted(set(frames.kind.tolist())):
        i = np.ones(len(frames), bool) if kind == "all" else frames.kind == kind
        part = frames.pick(i)
        cn, co = (np.array(list(per_session(b[i], part).values())) for b in (bn, bo))
        miss, miss_lo, miss_hi = _paired(cn, co, 0, 1, rng)
        false, false_lo, false_hi = _paired(cn, co, 2, 3, rng)
        slices[kind] = {"missed_old": float(co[:, 0].sum() / max(co[:, 1].sum(), 1)),
                        "missed_new": float(cn[:, 0].sum() / max(cn[:, 1].sum(), 1)),
                        "false_old": float(co[:, 2].sum() / max(co[:, 3].sum(), 1)),
                        "false_new": float(cn[:, 2].sum() / max(cn[:, 3].sum(), 1)), "sessions": len(cn)}
        if kind == "all":
            if miss > MISS_SLACK or miss_lo > 0:
                bad.append(f"misses more overall ({100 * miss:+.2f} points)")
            if false > FALSE_SLACK:
                bad.append(f"blocks more empty cells ({100 * false:+.2f} points)")
        elif miss_lo > 0 or miss > SLICE_SLACK:
            bad.append(f"misses more on '{kind}' ({100 * miss:+.2f} points)")
        if kind in ("all", "live"):
            if miss_hi < 0:
                better.append(f"misses fewer on '{kind}' ({100 * miss:+.2f} points)")
            if false_hi < 0:
                better.append(f"fewer false blocks on '{kind}' ({100 * false:+.2f} points)")
    if not bad and not better:
        bad.append("no better than the live model")
    if not bad and regression is not None:
        bad += regression(new)
    return Verdict(not bad, bad or better, slices)


def _session_job(job):
    model, effect, colours = job
    import cv2
    cv2.setNumThreads(1)
    from perception.pipeline import DetectParams, Perception
    from perception.scenario import score_session, table_session
    from perception.synth import Realism, Renderer, default_rig
    rig, truth = default_rig(), table_session(colours)
    rend = Renderer(*rig, seed=3, realism=Realism.preset("off" if effect == "none" else effect))
    frames = [rend.render(t.scene) for t in truth]
    params = DetectParams(lighting="local", robot_shadows=True, edges=True, marker_retry=True, learned=True)
    r = score_session(truth, frames, params=params, rig=rig, model=model)
    out = []
    if r["missed"]:
        out.append(f"{len(r['missed'])} obstacle cells reported free in the scripted session ({effect}, {colours})")
    if r["hidden_free"]:
        out.append(f"a robot without a marker on a free cell ({effect}, {colours})")
    return out


def regression(model, workers: int = 3) -> List[str]:
    """Run the scripted sessions through the whole pipeline. Returns what went wrong."""
    jobs = [(model, *r) for r in REGRESSION]
    if workers <= 1:
        return [p for j in jobs for p in _session_job(j)]
    import multiprocessing as mp
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        return [p for r in ex.map(_session_job, jobs) for p in r]
