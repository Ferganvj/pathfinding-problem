"""The model: a small ensemble of neural networks answering "is this tile floor?"

Five networks (two hidden layers each) trained from different random starts on
different samples. Their average is the answer; how much they disagree tells how
sure it is. Outputs are temperature-scaled on held-out sessions, and the three
cell thresholds are set there too:

- `clear_below`: a cell the classical pipeline blocks may be cleared only if every
  network puts the chance of an object below this, for every tile in it. It is never
  above `SURE` (10 %), and lower where conformal risk control (Angelopoulos et al.
  2022) asks for it: on sessions like the calibration ones, the expected share of
  occupied cells cleared stays at or below `RISK`. That covers one model on one
  calibration set. It isn't promised for another kind of table, nor for the best of
  many candidates; the anomaly check (learn/anomaly.py) and the gate are for those.
- `unknown_above`, `block_above`: a cell the classical pipeline calls clear becomes
  UNKNOWN or BLOCKED above these, set so floor cells rarely reach them.

Files are plain .npz arrays read with `allow_pickle=False`, next to a JSON
manifest with their SHA-256; a model that doesn't match its manifest isn't used.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .features import N_FEATURES, NAMES

SURE = 0.1
RISK = 0.02                              # most occupied cells the model may clear, in expectation
FALSE_UNKNOWN, FALSE_BLOCK = 0.002, 0.0005   # share of floor cells that may read UNKNOWN / BLOCKED
HIDDEN = (128, 64)
Net = List[Tuple[np.ndarray, np.ndarray]]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _logits(net: Net, x: np.ndarray) -> np.ndarray:
    for w, b in net[:-1]:
        x = np.maximum(x @ w + b, 0)
    w, b = net[-1]
    return (x @ w + b)[..., 0]


@dataclass
class FloorModel:
    nets: List[Net]
    mean: np.ndarray
    std: np.ndarray
    temperature: float = 1.0
    clear_below: float = 0.0             # 0: never clears anything
    unknown_above: float = 1.1           # above 1: never adds anything
    block_above: float = 1.1
    manifest: Dict = field(default_factory=dict)

    # --- use --------------------------------------------------------------------------

    def tiles(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(average, highest) probability over the networks that a tile is NOT floor."""
        x = (features - self.mean) / self.std
        flat = x.reshape(-1, x.shape[-1])
        z = np.stack([_logits(n, flat) for n in self.nets]) / self.temperature
        p = _sigmoid(z).reshape(len(self.nets), *features.shape[:-1])
        return p.mean(0), p.max(0)

    # --- files ------------------------------------------------------------------------

    def _bytes(self) -> bytes:
        arrays = {"mean": self.mean, "std": self.std,
                  "scalars": np.array([self.temperature, self.clear_below, self.unknown_above, self.block_above])}
        for i, net in enumerate(self.nets):
            for j, (w, b) in enumerate(net):
                arrays[f"n{i}_w{j}"], arrays[f"n{i}_b{j}"] = w, b
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        return buf.getvalue()

    def save(self, path) -> Dict:
        """Write `path` (.npz) and its manifest (.json). Returns the manifest."""
        path = Path(path)
        data = self._bytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.manifest = {**self.manifest, "features": NAMES, "sha256": hashlib.sha256(data).hexdigest()}
        path.with_suffix(".json").write_text(json.dumps(self.manifest, indent=2, sort_keys=True))
        return self.manifest

    @classmethod
    def load(cls, path) -> "FloorModel":
        path = Path(path)
        data = path.read_bytes()
        manifest = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(data).hexdigest() != manifest.get("sha256"):
            raise ValueError(f"{path.name} doesn't match the checksum in its manifest: not used")
        if manifest.get("features") != NAMES:
            raise ValueError(f"{path.name} was trained on other features: retrain it")
        z = np.load(io.BytesIO(data), allow_pickle=False)
        nets, i = [], 0
        while f"n{i}_w0" in z:
            j, net = 0, []
            while f"n{i}_w{j}" in z:
                net.append((z[f"n{i}_w{j}"], z[f"n{i}_b{j}"]))
                j += 1
            nets.append(net)
            i += 1
        return cls(nets, z["mean"], z["std"], *(float(v) for v in z["scalars"]), manifest=manifest)


# --- training ---------------------------------------------------------------------------

def _train_net(x, y, w, seed, epochs, batch=4096, lr=5e-3) -> Net:
    rng = np.random.default_rng(seed)
    sizes = (x.shape[1],) + HIDDEN + (1,)
    net = [(rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32))
           for a, b in zip(sizes, sizes[1:])]
    m = [[np.zeros_like(q) for q in layer] for layer in net]
    v = [[np.zeros_like(q) for q in layer] for layer in net]
    pick = rng.choice(len(x), len(x))                       # each network learns from its own resample
    step, total = 0, epochs * (len(x) // batch)
    for _ in range(epochs):
        order = rng.permutation(pick)
        for k in range(len(x) // batch):
            i = order[k * batch:(k + 1) * batch]
            acts = [x[i]]
            for wt, b in net[:-1]:
                acts.append(np.maximum(acts[-1] @ wt + b, 0))
            z = (acts[-1] @ net[-1][0] + net[-1][1])[:, 0]
            g = ((_sigmoid(z) - y[i]) * w[i] / batch)[:, None].astype(np.float32)
            step += 1
            rate = lr * 0.5 * (1 + np.cos(np.pi * step / max(total, 1)))
            grads = [None] * len(net)
            for j in range(len(net) - 1, -1, -1):
                wt = net[j][0]
                grads[j] = (acts[j].T @ g + 1e-5 * wt, g.sum(0))
                if j:
                    g = (g @ wt.T) * (acts[j] > 0)
            new = []
            for j, layer in enumerate(net):
                out = []
                for q in (0, 1):
                    m[j][q] = 0.9 * m[j][q] + 0.1 * grads[j][q]
                    v[j][q] = 0.999 * v[j][q] + 0.001 * grads[j][q] ** 2
                    mh, vh = m[j][q] / (1 - 0.9 ** step), v[j][q] / (1 - 0.999 ** step)
                    out.append((layer[q] - rate * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32))
                new.append(tuple(out))
            net = new
    return net


def train(x: np.ndarray, y: np.ndarray, seed: int = 0, members: int = 5, epochs: int = 14,
          miss_weight: float = 1.0) -> FloorModel:
    """Fit the ensemble on tiles `x` with labels `y` (1: not floor). Both kinds of tile
    weigh the same in total; the price of missing an object is set in `calibrate`, not here."""
    if x.ndim != 2 or x.shape[1] != N_FEATURES:
        raise ValueError(f"expected {N_FEATURES} features per tile, got {x.shape}")
    mean, std = x.mean(0), x.std(0) + 1e-3
    xs = ((x - mean) / std).astype(np.float32)
    share = max(float(y.mean()), 1e-3)
    w = np.where(y > 0.5, miss_weight * 0.5 / share, 0.5 / (1 - share)).astype(np.float32)
    w /= w.mean()
    with ThreadPoolExecutor(min(members, 4)) as pool:         # numpy lets go of the GIL in the heavy parts
        nets = list(pool.map(lambda i: _train_net(xs, y.astype(np.float32), w, seed * 100 + i, epochs), range(members)))
    return FloorModel(nets, mean.astype(np.float32), std.astype(np.float32))


@dataclass
class CalibrationSet:
    """Held-out sessions: per frame the tile features, tile labels (-1: ignore) and cell facts."""
    session: np.ndarray                  # (frames,)
    features: np.ndarray                 # (frames, rows·5, cols·5, F)
    tiles: np.ndarray                    # (frames, rows·5, cols·5) int8: 1 not floor, 0 floor, -1 ignore
    occupied: np.ndarray                 # (frames, rows, cols) bool: an object stands or hovers here
    empty: np.ndarray                    # (frames, rows, cols) bool: nothing but table visible
    classical: np.ndarray                # (frames, rows, cols) bool: the classical pipeline blocks it
    normal: np.ndarray                   # (frames, rows, cols) bool: passes the empty-table check


def cell_scores(model: FloorModel, features: np.ndarray, rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per cell: (score for blocking, score for clearing). Blocking uses the second-highest tile
    of the average, so one odd tile can't block a cell; clearing the highest tile of any network."""
    from .features import to_cells
    if features.ndim > 3:
        out = [cell_scores(model, f.astype(np.float32), rows, cols) for f in features]    # one at a time: less memory
        return np.stack([a for a, _ in out]), np.stack([b for _, b in out])
    avg, top = model.tiles(features)
    return np.sort(to_cells(avg, rows, cols), -1)[..., -2], to_cells(top, rows, cols).max(-1)


def calibration_set(data) -> CalibrationSet:
    """From labelled frames (learn.data.Frames)."""
    return CalibrationSet(data.session, data.features, data.tiles, data.occupied, data.empty,
                          data.classical, data.normal)


def calibrate(model: FloorModel, cal: CalibrationSet, risk: float = RISK, live: Optional[FloorModel] = None) -> Dict:
    """Set the temperature and the three thresholds. Returns what was measured.

    With `live`, the thresholds are then tightened until the model misses no more
    occupied cells here than the live model does. A new model may block less only by
    telling things apart better, never by taking more risk.
    """
    which = np.flatnonzero(cal.tiles.ravel() >= 0)
    if len(which) > 200_000:                               # plenty for one number
        which = np.sort(np.random.default_rng(0).permutation(which)[:200_000])
    y = cal.tiles.ravel()[which].astype(np.float64)
    x = cal.features.reshape(-1, cal.features.shape[-1])[which].astype(np.float32)
    x = ((x - model.mean) / model.std).astype(np.float32)
    z = np.stack([_logits(n, x) for n in model.nets]).astype(np.float64)
    def nll(t):
        p = np.clip(_sigmoid(z / t).mean(0), 1e-7, 1 - 1e-7)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    temps = np.exp(np.linspace(np.log(0.5), np.log(4), 25))
    model.temperature = float(temps[int(np.argmin([nll(t) for t in temps]))])
    rows, cols = cal.occupied.shape[1:]
    block, clear = cell_scores(model, cal.features, rows, cols)
    floor = np.sort(block[cal.empty])
    if len(floor):
        model.unknown_above = float(max(0.5, floor[min(len(floor) - 1, int((1 - FALSE_UNKNOWN) * len(floor)))]))
        model.block_above = float(max(0.8, model.unknown_above,
                                      floor[min(len(floor) - 1, int((1 - FALSE_BLOCK) * len(floor)))]))
    # Conformal risk control: per session, the share of occupied cells that would be cleared by
    # the whole rule (the model and the empty-table check). (losses + 1) / (n + 1) <= risk needs
    # at least 1 / risk - 1 sessions with obstacles; with fewer, nothing is ever cleared.
    risky = cal.occupied & cal.classical
    sessions = [s for s in np.unique(cal.session) if risky[cal.session == s].any()]
    n = len(sessions)
    model.clear_below = 0.0
    for lam in np.geomspace(1e-4, SURE, 30):
        cleared = (clear < lam) & cal.normal
        loss = [float(cleared[cal.session == s][risky[cal.session == s]].mean()) for s in sessions]
        if n and (sum(loss) + 1) / (n + 1) <= risk:
            model.clear_below = float(lam)
        else:
            break
    if live is not None:
        def missed(clear_below, unknown_above, block=block, clear=clear):
            blocked = (cal.classical & ~((clear < clear_below) & cal.normal)) | (block > unknown_above)
            return int((cal.occupied & ~blocked).sum())
        def false(clear_below, unknown_above):
            blocked = (cal.classical & ~((clear < clear_below) & cal.normal)) | (block > unknown_above)
            return int((cal.empty & blocked).sum())
        budget = missed(live.clear_below, live.unknown_above, *cell_scores(live, cal.features, rows, cols))
        # Of all pairs within the budget (and the limits set above), the one blocking the fewest empty cells.
        flags = np.unique(np.concatenate([np.linspace(0.5, model.unknown_above, 25), [model.unknown_above]]))
        clears = np.concatenate([[0.0], model.clear_below * np.geomspace(0.02, 1, 12)])
        pairs = [(false(c, u), c, u) for u in flags for c in clears if missed(c, u) <= budget]
        if pairs:
            _, model.clear_below, model.unknown_above = (float(v) for v in min(pairs))
        else:                                              # can't match it: as careful as possible; the gate decides
            model.clear_below, model.unknown_above = 0.0, 0.5
    return {"temperature": model.temperature, "clear_below": model.clear_below,
            "unknown_above": model.unknown_above, "block_above": model.block_above, "sessions": n, "risk": risk}
