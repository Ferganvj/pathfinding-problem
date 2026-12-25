"""How the classical and the learned view of a cell are combined (the written rule from PLAN.md).

1. A cell is occupied if either says so.
2. In doubt (the model finds something the classical pipeline doesn't, without
   being sure) the cell is UNKNOWN, which robots treat as blocked.
3. The model may overrule a classical "occupied", for example a shadow, only if
   - every network is sure every tile in the cell is floor (`clear_below`),
   - the cell passes the empty-table check,
   - nothing moves in it and no robot has just lost its marker beside it, and
   - no robot is in, or moving into, a neighbouring cell. That applies when the
     cell isn't free yet; a cell already cleared stays clear as a robot comes by.
4. What the classical view can't tell (it looks like a robot's own shadow, or like
   something grey standing in it) the model may settle either way, by the same
   conditions, also beside robots. If it can't, the cell keeps its state.
   The time filter then still wants 10 such frames in a row before it's FREE.
"""
from __future__ import annotations

import numpy as np

from perception.cells import AMBIGUOUS, CLEAR, MOVING, OCCUPIED


def combine(obs: np.ndarray, block: np.ndarray, clear: np.ndarray, normal: np.ndarray, model,
            already_free: np.ndarray, guarded: np.ndarray, near_lost: np.ndarray):
    """Returns (observation per cell, cells the model cleared, cells it added)."""
    out = obs.copy()
    floor = (clear < model.clear_below) & normal & ~near_lost
    may_clear = floor & (((obs == OCCUPIED) & (already_free | ~guarded)) | (obs == AMBIGUOUS))
    out[may_clear] = CLEAR
    out[(obs == AMBIGUOUS) & (block > model.block_above)] = OCCUPIED
    was_clear = obs == CLEAR
    out[was_clear & (block > model.unknown_above)] = MOVING              # the filter turns this into UNKNOWN
    out[was_clear & (block > model.block_above)] = OCCUPIED
    return out, may_clear, was_clear & (block > model.unknown_above)
