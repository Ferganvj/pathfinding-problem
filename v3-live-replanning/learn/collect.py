"""Saving the frames worth learning from, with labels the model had no part in.

Which frames: those where the model overruled or added to the classical view, where
it wasn't sure, where a person corrected it, and now and then a random one, so the
collection isn't only hard cases.

Where labels come from. Never from the model itself: learning from its own answers
would make it surer of its mistakes. Accepted evidence, strongest first:
- `person`: someone clicked the cell in the live window.
- `renderer`: on the virtual table, the renderer knows.
- `empty`: a person just confirmed the table is empty by taking a new reference.
- `swept`: a real robot was standing here a moment ago and has moved on, so what
  is visible now is table top, shadows included. Only where nothing moves and the
  empty-table check (learn/anomaly.py) agrees: a hand may have pushed the robot.
- `colour`: the colour is far from the table's. Shadows don't do that; objects do.
Without a renderer this evidence is thin: it says little about grey or pale objects,
and nothing would notice a model that clears those. So with a real camera a new model
isn't switched on without a person's OK (learn/improve.py).

A scene that hasn't changed since the last saved case isn't saved again.
Tiles without evidence stay unlabelled and are ignored in training.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from perception.cells import MOVING

from .data import Frames
from .features import NAMES, TILES_PER_CELL, to_cells

COLOUR_SURE = 2.5                         # 25 Lab units of colour alone
_COLOUR, _LIGHT, _MATCH = NAMES.index("colour"), NAMES.index("light"), NAMES.index("pattern_match")


class Collector:
    def __init__(self, root, gap_s: float = 1.0, random_every_s: float = 10.0, keep: int = 1500, seed: int = 0):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.gap_s, self.random_every_s, self.keep = gap_s, random_every_s, keep
        self.run_id = int(time.time()) % 10 ** 9
        self.saved = 0                                     # labelled cases saved in this run
        self.broken = ""                                   # why saving has stopped, if it has
        self._tally = self.root / "saved_ever.txt"         # thinning removes files, never from this count
        self.ever = max(int(self._tally.read_text() or 0) if self._tally.exists() else 0, len(self.files()))
        self._rng = np.random.default_rng(seed)
        self._last_look: Optional[np.ndarray] = None
        self._last = self._last_random = -1e9
        self._robots: deque = deque()                      # (time, positions of real robots)
        self._n = 0

    # --- labels -----------------------------------------------------------------------------

    def evidence(self, per, frame, snap) -> Optional[Dict]:
        """Tile labels for the frame `per` just processed, or None if nothing is known about it."""
        s, f = per.spec, per.last_features
        self._robots.append((snap.t, [r.xy_mm for r in snap.robots.values()]))
        while self._robots and snap.t - self._robots[0][0] > 1.2:
            self._robots.popleft()
        if f is None or not snap.healthy:
            return None
        if frame.objects is not None:
            from .data import tile_truth
            tiles, occupied, empty = tile_truth(per, frame.objects, s)
            return dict(tiles=tiles, occupied=occupied, empty=empty, source="renderer")
        tiles = np.full(f.shape[:2], -1, np.int8)
        import cv2
        covered = cv2.resize(per.last_robot_mask.astype(np.float32), (f.shape[1], f.shape[0]),
                             interpolation=cv2.INTER_AREA) > 0.02
        still = np.repeat(np.repeat(per.last_obs != MOVING, TILES_PER_CELL, 0), TILES_PER_CELL, 1)
        mm = s.cell_mm / TILES_PER_CELL
        ys, xs = np.mgrid[:f.shape[0], :f.shape[1]] * mm + mm / 2
        plain = np.repeat(np.repeat(~per.last_occupied | per.last_normal, TILES_PER_CELL, 0), TILES_PER_CELL, 1)
        sources = []
        for t, places in self._robots:
            if 0.3 <= snap.t - t:
                for x, y in places:
                    under = (np.hypot(xs - x, ys - y) < 0.7 * s.robot_radius_mm) & ~covered & still & plain
                    if under.any():
                        tiles[under] = 0
                        sources.append("swept")
        sure = (f[..., _COLOUR] > COLOUR_SURE) & ~covered & still
        if sure.any():
            tiles[sure] = 1
            sources.append("colour")
        if not sources:
            return None
        return dict(tiles=tiles, **self._cells(tiles, s), source="+".join(sorted(set(sources))))

    @staticmethod
    def _cells(tiles, s) -> Dict:
        c = to_cells(tiles, s.rows, s.cols)
        return dict(occupied=(c == 1).any(-1), empty=(c == 0).all(-1))

    # --- collecting ----------------------------------------------------------------------------

    def after_frame(self, per, frame, snap) -> Optional[Dict]:
        """Look at the frame `per` just processed; save it if it is worth it. Returns its evidence."""
        ev = self.evidence(per, frame, snap)
        if ev is None or snap.t - self._last < self.gap_s:
            return ev
        why = self._why(per, snap)
        look = per.last_features[..., [_LIGHT, _COLOUR, _MATCH]]
        if why and (self._last_look is None or self._differs(look)):
            self._last_look = look.copy()
            self._save(per, ev, why, snap.t)
        return ev

    def _differs(self, look: np.ndarray) -> bool:
        """Has the scene changed since the last case? A hundred copies of one picture teach nothing."""
        d = np.abs(look - self._last_look)
        return bool(((d[..., 0] > 0.08) | (d[..., 1] > 0.6)).mean() > 0.01)

    def _why(self, per, snap) -> str:
        sc, m = per.last_scores, per.model
        if "block" in sc and m is not None:
            if sc["cleared"].any() or sc["added"].any():
                return "disagrees"
            waiting = per.last_occupied & per.last_normal & (sc["clear"] >= m.clear_below)
            leaning = ~per.last_occupied & (sc["block"] > 0.5 * m.unknown_above)
            if waiting.any() or leaning.any():
                return "unsure"
        if snap.t - self._last_random >= self.random_every_s:
            self._last_random = snap.t
            return "random"
        return ""

    def add_empty(self, per, t: float) -> None:
        """The table is known to be empty in the frame `per` just processed."""
        if per.last_features is not None:
            tiles = np.zeros(per.last_features.shape[:2], np.int8)
            self._save(per, dict(tiles=tiles, **self._cells(tiles, per.spec), source="empty"), "reference", t)

    def add_correction(self, per, cell, is_floor: bool, t: float) -> bool:
        """A person says what is in one cell of the last frame."""
        f = per.last_features
        if f is None or not per.spec.inside(cell):
            return False
        k = TILES_PER_CELL
        part = (slice(cell[1] * k, (cell[1] + 1) * k), slice(cell[0] * k, (cell[0] + 1) * k))
        tiles = np.full(f.shape[:2], -1, np.int8)
        if is_floor:
            tiles[part] = 0
        else:                                              # an object may fill only part of the cell
            g = f[part]
            differs = (np.abs(g[..., _LIGHT]) > 0.1) | (g[..., _COLOUR] > 0.5) | (g[..., _MATCH] < 0.3)
            tiles[part] = np.where(differs, 1, -1)
        self._save(per, dict(tiles=tiles, **self._cells(tiles, per.spec), source="person"), "corrected", t)
        return True

    def _save(self, per, ev, why: str, t: float) -> None:
        self._last = t
        if self.broken:
            return
        self._n += 1
        # Frames close in time look alike: a minute counts as one session, for fair splits.
        session = self.run_id * 1000 + int(t // 60) % 1000
        name = f"{self.run_id:09d}-{self._n:05d}.npz"
        tmp = self.root / (name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, session=session, features=per.last_features.astype(np.float16), tiles=ev["tiles"],
                                occupied=ev["occupied"], empty=ev["empty"], classical=per.last_occupied,
                                normal=per.last_normal, source=ev["source"], why=why)
        tmp.rename(self.root / name)
        self.saved += 1
        self.ever += 1
        self._tally.write_text(str(self.ever))
        old = self.files()
        while len(old) > self.keep:                        # one at random from the older three quarters, so that
            old.pop(int(self._rng.integers(max(1, 3 * len(old) // 4)))).unlink(missing_ok=True)    # all times stay represented

    def files(self) -> List[Path]:
        return sorted(self.root.glob("*.npz"))


def load_cases(files: Sequence[Path]) -> Optional[Frames]:
    """Saved cases as labelled frames of kind "live"."""
    rows: Dict[str, List] = {}
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            for k in ("session", "features", "tiles", "occupied", "empty", "classical", "normal"):
                rows.setdefault(k, []).append(z[k])
    if not rows:
        return None
    return Frames(kind=np.array(["live"] * len(rows["session"])), **{k: np.array(v) for k, v in rows.items()})
