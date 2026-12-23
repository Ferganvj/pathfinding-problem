"""Score a model against exact labels, cell by cell and slice by slice, with confidence intervals.

Two error rates, both about single frames (before any filtering over time):
- **missed**: share of occupied cells the combined view would call free. The
  safety metric.
- **false**: share of empty cells it would block or call unknown.

Intervals come from resampling whole sessions, because frames of one session look
alike and don't count as independent.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .data import Frames
from .model import FloorModel, cell_scores


def blocked_cells(model: Optional[FloorModel], data: Frames) -> np.ndarray:
    """Cells the combined view blocks or calls unknown; without a model, the classical view."""
    if model is None:
        return data.classical
    rows, cols = data.occupied.shape[1:]
    block, clear = cell_scores(model, data.features, rows, cols)
    cleared = data.classical & (clear < model.clear_below) & data.normal
    return (data.classical & ~cleared) | (block > model.unknown_above)


def _rate(wrong: np.ndarray, of: np.ndarray) -> float:
    return float(wrong.sum() / max(of.sum(), 1))


def per_session(blocked: np.ndarray, data: Frames) -> Dict[int, Tuple[int, int, int, int]]:
    """session → (missed cells, occupied cells, false cells, empty cells)."""
    out = {}
    for s in np.unique(data.session):
        i = data.session == s
        out[int(s)] = (int((data.occupied[i] & ~blocked[i]).sum()), int(data.occupied[i].sum()),
                       int((data.empty[i] & blocked[i]).sum()), int(data.empty[i].sum()))
    return out


def _interval(counts: np.ndarray, a: int, b: int, rng, rounds=1000) -> Tuple[float, float]:
    n = len(counts)
    pick = counts[rng.integers(0, n, (rounds, n))].sum(1)
    return tuple(float(v) for v in np.percentile(pick[:, a] / np.maximum(pick[:, b], 1), [2.5, 97.5]))


def report(model: Optional[FloorModel], data: Frames, seed: int = 0) -> Dict[str, Dict]:
    """slice → {missed, missed_ci, false, false_ci, sessions}; "all" is every slice together."""
    blocked = blocked_cells(model, data)
    rng = np.random.default_rng(seed)
    out = {}
    for kind in ["all"] + sorted(set(data.kind.tolist())):
        i = np.ones(len(data), bool) if kind == "all" else data.kind == kind
        part = data.pick(i)
        counts = np.array(list(per_session(blocked[i], part).values()))
        out[kind] = {"missed": _rate(part.occupied & ~blocked[i], part.occupied), "missed_ci": _interval(counts, 0, 1, rng),
                     "false": _rate(part.empty & blocked[i], part.empty), "false_ci": _interval(counts, 2, 3, rng),
                     "sessions": len(counts)}
    return out


def table(named: Dict[str, Dict[str, Dict]]) -> str:
    """Several reports side by side, as text."""
    lines = [f"{'slice':9s}" + "".join(f"  {n:>12s} missed   false" for n in named)]
    for kind in next(iter(named.values())):
        lines.append(f"{kind:9s}" + "".join(
            f"  {100 * r[kind]['missed']:18.2f}% {100 * r[kind]['false']:6.2f}%" for r in named.values()))
    return "\n".join(lines)
