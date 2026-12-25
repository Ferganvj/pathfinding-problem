"""The loop that makes the model better while the system is used (M8).

    collect → retrain in the background → gate → trial → live → watch → (roll back)

- **Collect** (learn/collect.py): hard frames, labelled by evidence the model had no
  part in.
- **Retrain** when `min_new` new cases are in: a separate low-priority process trains
  a new model from scratch on the starting data plus the cases collected so far (at most
  `keep`, thinned out at random), so earlier lessons aren't forgotten. The model in use never changes while it is in use.
- **Gate** (learn/gate.py): the new model must beat the live one on fresh test
  sessions without being worse on any slice.
- **Trial**: for `trial_frames` frames the new model only watches. It fails if it
  keeps clearing a cell that evidence says is occupied, or is unsure much more often
  than the live one.
- **Live**, and watched for `watch_frames` with the same two checks. If they fail, the
  previous version comes back at once.

On the virtual table all of that is automatic, because the renderer knows what is there
in every frame. With a real camera nothing knows that: the evidence is too thin for the
trial to notice a model that clears grey objects, and the gate's test scenes are
rendered. So there a new model waits until a person says `approve()`.

One folder, one program: a lock file keeps a second window from learning into it.

Nothing here touches what keeps robots safe: the classical pipeline, the time filter,
the combination rule and the engine's shield work the same whichever model is live.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import signal
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from .collect import Collector, load_cases
from .registry import Registry


@dataclass
class ImproveSettings:
    min_new: int = 60                    # retrain after this many new labelled cases
    trial_frames: int = 300              # about 10 s of watching
    watch_frames: int = 900
    members: int = 5
    epochs: int = 14
    base_tiles: int = 700_000            # tiles taken from the starting data
    gate_sessions: int = 110             # ten per slice
    gate_frames: int = 5
    workers: int = 4                     # processes for rendering test sessions
    regression: bool = True
    slack: float = 0.01                  # how much more of the table may read UNKNOWN than with the live model


# --- one training cycle (runs in its own process) --------------------------------------------

def base_files(root: Path):
    return root / "base_tiles.npz", root / "calib.npz"


def build_base(root: Path, sessions: int = 390, calib_sessions: int = 130, workers: int = 8) -> None:
    """Render the starting data, if it isn't there yet (a few minutes, once)."""
    from .data import TRAIN_KINDS, make_frames, make_tiles
    tiles, calib = base_files(root)
    root.mkdir(parents=True, exist_ok=True)
    # Written under another name first, so that a run cut short can't leave half a file behind.
    if not tiles.exists():
        x, y = make_tiles(10_000, sessions, TRAIN_KINDS, workers=workers)
        digest = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
        np.savez(root / "part.npz", x=x, y=y, digest=digest)
        os.replace(root / "part.npz", tiles)
    if not calib.exists():
        make_frames(20_000, calib_sessions, TRAIN_KINDS, workers=workers).save(root / "part.npz")
        os.replace(root / "part.npz", calib)


def _commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                              cwd=Path(__file__).resolve().parent).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def live_split(cases, use: str) -> np.ndarray:
    """Which live cases are for "train", "calibrate" or "gate". Whole minutes, never single frames."""
    k = cases.session % 5
    return {"train": k >= 2, "calibrate": k == 1, "gate": k == 0}[use]


def train_model(root: Path, st: ImproveSettings, seed: int, case_files: List[Path], live=None):
    """A calibrated model from the starting data plus the given cases, with its manifest.
    It is tuned to miss no more than `live`, if given."""
    from .data import Frames, training_tiles
    from .model import calibrate, calibration_set, train
    tiles, calib = base_files(root)
    with np.load(tiles, allow_pickle=False) as z:
        x, y, digest = z["x"], z["y"].astype(np.float32), str(z["digest"])
    rng = np.random.default_rng(seed)
    if len(x) > st.base_tiles:
        i = rng.permutation(len(x))[:st.base_tiles]
        x, y = x[i], y[i]
    x = x.astype(np.float32)
    cal = Frames.load(calib)
    cases = load_cases(case_files)
    n_cases = 0 if cases is None else len(cases)
    if cases is not None:
        learn, held = live_split(cases, "train"), live_split(cases, "calibrate")
        if learn.any():
            cx, cy = training_tiles(cases.pick(learn), 500, seed)
            times = max(1, min(4, int(0.3 * len(x) / max(len(cx), 1))))     # enough weight to matter
            x, y = np.concatenate([x] + [cx] * times), np.concatenate([y] + [cy] * times)
        if held.any():
            cal = Frames.join([cal, cases.pick(held)])
    model = train(x, y, seed=seed, members=st.members, epochs=st.epochs)
    found = calibrate(model, calibration_set(cal), live=live)
    model.manifest = {"trained": time.strftime("%Y-%m-%d %H:%M"), "seed": seed, "code": _commit(), "base_data": digest,
                      "tiles": int(len(x)), "live_cases": n_cases, "calibration": found,
                      "settings": {"members": st.members, "epochs": st.epochs}}
    return model, cases


def run_cycle(root, registry_root, cases_root, settings: Dict, seed: int, change: Optional[Callable] = None) -> Dict:
    """Train, gate and, if accepted, store a new version. `change` alters the new model before
    the gate, for tests that a bad one is turned away."""
    from .data import KINDS, Frames, make_frames
    from .gate import compare, regression
    st, root = ImproveSettings(**settings), Path(root)
    t0 = time.time()
    build_base(root, workers=st.workers)
    registry = Registry(registry_root)
    files = sorted(Path(cases_root).glob("*.npz"))
    model, cases = train_model(root, st, seed, files, registry.load())
    if change is not None:
        model = change(model)
    test = make_frames(1_000_000 + 1000 * seed, st.gate_sessions, KINDS, st.gate_frames, workers=st.workers)
    if cases is not None and live_split(cases, "gate").any():
        test = Frames.join([test, cases.pick(live_split(cases, "gate"))])
    verdict = compare(model, registry.load(), test, (lambda m: regression(m, st.workers)) if st.regression else None, seed,
                      first=registry.load("v1") if "v1" in registry.versions() else None)
    model.manifest["gate"] = {"verdict": str(verdict), "slices": verdict.slices, "against": registry.live}
    version = registry.add(model) if verdict.accepted else None
    return {"accepted": verdict.accepted, "reasons": verdict.reasons, "slices": verdict.slices, "version": version,
            "cases": len(files), "seconds": round(time.time() - t0, 1)}


def _cycle_process(out, args) -> None:
    os.setsid()                                            # a group of its own, so close() reaches its helpers too
    os.nice(10)                                            # never in the way of the live loop
    import cv2
    cv2.setNumThreads(1)
    try:
        result = run_cycle(*args)
    except Exception as e:                                 # report it; the live model just stays
        result = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    tmp = Path(out).with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.rename(out)


# --- the live side ---------------------------------------------------------------------------

class _Watch:
    """Compares a model's view with the evidence and with a yardstick, frame by frame.

    Wrongly clearing a cell counts once it happens in the same cell `IN_A_ROW` frames
    running: a single frame can't free a cell, since the time filter wants ten.
    """
    IN_A_ROW = 3

    def __init__(self, version: str, frames: int, limit: float):
        self.version, self.need, self.limit = version, frames, limit
        self.frames = self.harm = 0
        self.unsure = 0.0
        self._run = 0                                      # per cell: wrong for this many frames running

    def add(self, cleared, added, occupied) -> None:
        self.frames += 1
        self.unsure += float(added.mean())
        if occupied is not None:
            self._run = np.where(cleared & occupied, self._run + 1, 0)
            self.harm += int((self._run == self.IN_A_ROW).sum())

    def problem(self) -> Optional[str]:
        if self.harm:
            return f"cleared {self.harm} cell{'s' * (self.harm > 1)} that hold an object"
        if self.frames >= min(100, self.need) and self.unsure / self.frames > self.limit:
            return f"unsure about {100 * self.unsure / self.frames:.1f} % of the table"
        return None

    @property
    def done(self) -> bool:
        return self.frames >= self.need


class InUse(RuntimeError):
    """Another program is learning into this folder."""


def _lock(root: Path):
    """An open file that keeps other programs out until it is closed (or this program ends)."""
    root.mkdir(parents=True, exist_ok=True)
    f = open(root / "lock", "w")
    try:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:                                    # not on Windows: one window is up to the user there
        pass
    except OSError:
        f.close()
        raise InUse(f"another window is learning into {root}") from None
    return f


class SelfImprover:
    """Owned by the live app, called after every frame. Training runs elsewhere; what happens
    here takes a few milliseconds. Raises `InUse` if the folder is taken."""

    def __init__(self, perception, root, settings: Optional[ImproveSettings] = None,
                 say: Callable[[str], None] = lambda text: None, start_method: str = "spawn"):
        self.per, self.root, self.st, self.say = perception, Path(root), settings or ImproveSettings(), say
        self._lockfile = _lock(self.root)
        self.registry = Registry(self.root / "models")
        self.collector = Collector(self.root / "cases")
        self.ctx = mp.get_context(start_method)
        self.proc = None
        self.cycles = 0
        self._out = self.root / "cycle.json"
        self._live = self.registry.live                    # as shown in the window
        self._trained_on = self._count_trained()
        self.waiting: Optional[str] = None                 # a version that passed its test and needs a person's OK
        self._truth = False                                # does the evidence come from a renderer that knows?
        self.trial: Optional[_Watch] = None
        self.watch: Optional[_Watch] = None
        self._usual = 0.0                                  # how much of the table the live model is unsure about
        self.last_result: Optional[Dict] = None
        if perception.model is None:
            perception.set_model(self.registry.load_live())

    def _count_trained(self) -> int:
        p = self.root / "trained.json"
        return json.loads(p.read_text())["cases"] if p.exists() else 0

    @property
    def state(self) -> str:
        trial, waiting = self.trial, self.waiting            # the perception thread may change them meanwhile
        what = ("training" if self.proc is not None else f"trying {trial.version}" if trial else
                f"{waiting} is ready: press U to use it" if waiting else f"{self._new}/{self.st.min_new} new cases")
        return f"model {self._live} · {what}"

    @property
    def _new(self) -> int:
        """Cases saved since the last training."""
        return max(0, self.collector.ever - self._trained_on)

    # --- every frame ------------------------------------------------------------------------

    def after_frame(self, frame, snap) -> None:
        """Called with the perception lock held, right after the frame was processed."""
        per = self.per
        ev = self.collector.after_frame(per, frame, snap)
        self._truth = ev is not None and ev["source"] == "renderer"
        occupied = None if ev is None else ev["occupied"]
        sc = per.last_scores
        if "added" in sc:
            self._usual = 0.99 * self._usual + 0.01 * float(sc["added"].mean())
        if self.trial and "shadow_block" in sc:
            m = per.shadow_model
            calm = per.last_occupied & per.last_normal
            self.trial.add(calm & (sc["shadow_clear"] < m.clear_below),
                           ~per.last_occupied & (sc["shadow_block"] > m.unknown_above), occupied)
            self._judge_trial()
        elif self.watch and "added" in sc:
            self.watch.add(sc["cleared"], sc["added"], occupied)
            self._judge_live()
        self._training()

    def _judge_trial(self) -> None:
        why = self.trial.problem()
        if why:
            self.registry.note("failed its trial", self.trial.version, why)
            self.say(f"Model {self.trial.version} failed its trial: {why}")
        elif not self.trial.done:
            return
        else:
            self.registry.promote(self.trial.version, f"passed the gate and {self.trial.frames} trial frames")
            self._live = self.trial.version
            self.per.set_model(self.per.shadow_model)
            self.say(f"Model {self.trial.version} is live: it passed its test and its trial")
            self.watch = _Watch(self.trial.version, self.st.watch_frames, 2 * self._usual + self.st.slack)
        self.per.shadow_model, self.trial = None, None

    def _judge_live(self) -> None:
        why = self.watch.problem()
        if why:
            self.registry.roll_back(why)
            self.per.set_model(self.registry.load_live())
            back = self._live = self.registry.live
            self.say(f"Model {self.watch.version} taken back ({why}); {back} is live again")
            self.watch = None
        elif self.watch.done:
            self.watch = None

    # --- training ------------------------------------------------------------------------------

    def _training(self) -> None:
        if self.proc is not None:
            if self._out.exists():
                self.proc.join(timeout=0.2)
                self.proc = None
                self._finished(json.loads(self._out.read_text()))
                self._out.unlink()
            elif not self.proc.is_alive():
                self.proc = None
                self.say("Training stopped unexpectedly; the live model stays")
            return
        if self.trial or self.watch or self.waiting or self.collector.saved == 0:
            return
        if self._new >= self.st.min_new:
            self.start_cycle()

    def start_cycle(self) -> bool:
        """Start training now, in the background. False if it is already running."""
        if self.proc is not None or self.trial:
            return False
        self._out.unlink(missing_ok=True)
        seed = len(self.registry.events) + self.cycles + int(time.time()) % 100_000
        args = (str(self.root), str(self.registry.root), str(self.collector.root), asdict(self.st), seed)
        self.proc = self.ctx.Process(target=_cycle_process, args=(str(self._out), args), name="v3-improve")
        self.proc.start()
        self.cycles += 1
        self._training_on = self.collector.ever
        self.say(f"Learning from {len(self.collector.files())} saved cases in the background")
        return True

    def _finished(self, r: Dict) -> None:
        self.last_result = r
        self._trained_on = self._training_on
        (self.root / "trained.json").write_text(json.dumps({"cases": self._trained_on}))
        if "error" in r:
            self.say(f"Training failed: {r['error']}")
        elif not r["accepted"]:
            self.registry.note("rejected by the gate", None, "; ".join(r["reasons"]))
            self.say(f"New model not used: {r['reasons'][0]}")
        elif self._truth:
            self.say(f"New model {r['version']} passed the test ({r['reasons'][0]}): trying it out")
            self._try(r["version"])
        else:
            self.waiting = r["version"]
            self.say(f"New model {r['version']} passed the test on rendered scenes. Press U to try it on yours")

    def _try(self, version: str) -> None:
        self.per.shadow_model = self.registry.load(version)
        self.trial = _Watch(version, self.st.trial_frames, 2 * self._usual + self.st.slack)

    def approve(self) -> bool:
        """A person wants the waiting model. It still goes through its trial."""
        if self.waiting is None or self.trial:
            return False
        version, self.waiting = self.waiting, None
        self.registry.note("approved by a person", version, "")
        self._try(version)
        return True

    def close(self) -> None:
        if self.proc is not None and self.proc.is_alive():
            try:                                           # nothing is lost: the cases are on disk
                os.killpg(self.proc.pid, signal.SIGTERM)   # with the processes that render for it
            except (ProcessLookupError, PermissionError):  # it hasn't got round to starting its own group yet
                self.proc.terminate()
            self.proc.join(timeout=2.0)
        self.proc = None
        self._lockfile.close()
