"""The live app's logic, without a window: camera → perception → map → replan → move.

- A perception thread takes the newest frame from the source, turns it into a
  snapshot, and hands the newest snapshot over. Frames that arrive while it is
  busy are skipped, never queued, so the map is never further behind than one
  frame plus processing time.
- `update(now)` (the window calls it every frame) applies the newest snapshot
  through MapSync, ticks the engine at 10 Hz, and keeps the robots busy with new
  goals.
- The engine's robots are virtual. Robots the camera sees are obstacles to them.
- Reroute latency: when something new in the way (cells turning BLOCKED or
  UNKNOWN) makes the engine replan, the time from the capture of the frame that
  showed it to the new plan being in force. Cells clearing and new goals don't count.

With `threaded=False` nothing runs in the background: `update` processes the
newest frame itself, so tests can step time exactly.
"""
from __future__ import annotations

import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from engine import deterministic_planner
from engine.live import LiveEngine
from perception.pipeline import DetectParams, Perception
from perception.rig import CameraModel, TableSpec
from world import BLOCKED, UNKNOWN, Snapshot
from world.sync import MapSync

Cell = Tuple[int, int]


@dataclass
class LiveSettings:
    robots: int = 4
    seed: int = 1
    tick_s: float = 0.1
    speeds: Tuple[int, int] = (3, 5)     # engine ticks per cell
    stale_s: float = 0.5                 # no healthy snapshot for this long: all robots stop
    keep_busy: bool = True               # give an arrived robot a new goal after `rest_s`
    rest_s: float = 1.0
    reference_frames: int = 8
    cut: str = "per-robot"               # commit cut for replans: "per-robot" or "shared" (engine/live.py)
    eager: bool = True                   # plan between ticks too, not only on them (engine.service())
    horizon: int = 2                     # moves each robot commits to while the planner works
    predict: bool = False                # plan around where moving things are heading (world/tracks.py)
    improve_dir: Optional[str] = None    # keep learning while running, with cases and models in this folder
    improve: Optional[object] = None     # learn.improve.ImproveSettings, or None for its defaults
    # perception options (perception/pipeline.py); the measured-best set is on, each can be switched
    detect: DetectParams = field(default_factory=lambda: DetectParams(
        lighting="local", robot_shadows=True, edges=True, marker_retry=True, learned=True))


@dataclass
class LogLine:
    t: float
    text: str


class LiveApp:
    def __init__(self, source, spec: TableSpec, cam: CameraModel, settings: Optional[LiveSettings] = None,
                 planner=None, threaded: bool = True, clock: Callable[[], float] = time.monotonic,
                 robots: Optional[Dict[str, Cell]] = None, goals: Optional[Dict[str, Cell]] = None):
        self.source, self.spec, self.cam = source, spec, cam
        self.settings = st = settings or LiveSettings()
        self.clock = clock
        self.threaded = threaded
        self.perception = Perception(spec, cam, st.detect)
        self._per_lock = threading.Lock()
        self.log: Deque[LogLine] = deque(maxlen=8)
        self.improver = None                                # learn.improve.SelfImprover, once started
        self.rng = random.Random(st.seed)
        if robots is None:
            cells = [(x, y) for y in range(spec.rows) for x in range(spec.cols)]
            picks = self.rng.sample(cells, 2 * st.robots)
            ids = [f"A{i + 1}" for i in range(st.robots)]
            robots, goals = dict(zip(ids, picks[:st.robots])), dict(zip(ids, picks[st.robots:]))
        self.ids = list(robots)
        self.engine = LiveEngine(spec.rows, spec.cols, set(), dict(robots), dict(goals),
                                 planner=planner or deterministic_planner(2000),
                                 speeds={r: self.rng.randint(*st.speeds) for r in self.ids},
                                 cut=st.cut, horizon=st.horizon)
        if st.improve_dir is not None:
            from learn.improve import InUse, SelfImprover
            try:
                self.improver = SelfImprover(self.perception, st.improve_dir, st.improve, say=self._say_later)
            except InUse as e:
                self._say(f"Not learning here: {e}")
        if self.improver is None and st.detect.learned:
            from learn.registry import BASE
            from learn.model import FloorModel
            if BASE.exists():
                self.perception.set_model(FloorModel.load(BASE))
        self.sync = MapSync(self.engine, stale_s=st.stale_s, predict=st.predict, tick_s=st.tick_s)
        self.snapshot: Optional[Snapshot] = None
        self.frame = None                                   # the frame the snapshot came from
        self._asked = -1e9                                  # when we last asked whether the table is really empty
        self.latencies: List[float] = []                    # seen → new plan in force, seconds
        self.paused = False
        self._acc = 0.0
        self._last_now: Optional[float] = None
        self._last_seq = 0
        self._new: Optional[Tuple[object, Snapshot]] = None
        self._new_lock = threading.Lock()
        self._change_t: Optional[float] = None              # capture time of the frame that changed the map
        self._arrived_at: Dict[str, float] = {}
        self._frame_times: Deque[float] = deque(maxlen=30)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # --- perception ------------------------------------------------------------------------

    def _process(self, frame) -> Snapshot:
        with self._per_lock:
            snap = self.perception.process(frame.image, frame.t)
            if self.improver is not None:
                try:
                    self.improver.after_frame(frame, snap)
                except Exception as e:                     # learning may fail; seeing must go on
                    self._say_later(f"Learning is off until restart: {type(e).__name__}: {e}")
                    self.improver.close()
                    self.improver = None
            return snap

    def _perceive_loop(self) -> None:
        while not self._stop.is_set():
            f = self.source.latest(after=self._last_seq, timeout=0.1)
            if f is None:
                continue
            self._last_seq = f.seq
            snap = self._process(f)
            with self._new_lock:
                self._new = (f, snap)

    def start(self) -> "LiveApp":
        """Start the source and the perception thread (threaded mode only; tests step by hand)."""
        if self.threaded and self._thread is None:
            self.source.start()
            self._stop.clear()
            self._thread = threading.Thread(target=self._perceive_loop, name="perception", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.improver is not None:
            self.improver.close()
        if self.threaded:
            self.source.stop()

    def capture_reference(self, timeout: float = 3.0) -> Tuple[bool, str]:
        """Take the empty-table reference from the next few frames. If the table didn't look empty
        a moment ago, it asks to be called again: a box in the reference would become invisible."""
        frames, seq, first = [], self._last_seq, None
        deadline = self.clock() + timeout
        while len(frames) < self.settings.reference_frames and self.clock() < deadline:
            f = self.source.latest(after=seq, timeout=0.2) if self.threaded else self._capture_now(seq)
            if f is not None:
                frames.append(f.image)
                first, seq = first or f, f.seq
        if len(frames) < self.settings.reference_frames:
            return False, "not enough frames from the camera"
        with self._per_lock:
            per, before, busy = self.perception, None, 0
            if per.reference is not None and per.process(first.image, first.t).healthy:
                before = per.last_features, per.last_occupied, per.last_normal    # as the old reference shows it
                # What the light can't explain. Shadows and a changed lamp pass the empty-table check.
                looks_empty = per.last_normal if per.last_features is not None else np.zeros_like(per.last_occupied)
                busy = int((per.last_occupied & ~looks_empty).sum())
            if busy and first.t - self._asked > 10.0:
                self._asked = first.t
                why = f"{busy} cells don't look empty. Clear the table, or press B again if it is clear"
                self._say(why)
                return False, why
            ok, why = per.capture_reference(frames)
            if ok and before is not None and before[0] is not None and not busy and self.improver is not None:
                # accepted, and nothing spoke against it: an empty table in today's light
                per.last_features, per.last_occupied, per.last_normal = before
                self.improver.collector.add_empty(per, first.t)
        self._say("Reference taken" if ok else f"Reference refused: {why}")
        return ok, why

    def _capture_now(self, seq):
        if hasattr(self.source, "capture"):
            self.source.capture()
        return self.source.latest(after=seq, timeout=0.5)

    # --- the loop --------------------------------------------------------------------------

    def _say(self, text: str) -> None:
        self.log.appendleft(LogLine(self.clock(), text))

    def _say_later(self, text: str) -> None:
        """From the perception thread."""
        self._say(text)

    def correct(self, cell: Cell) -> Optional[str]:
        """A person says the map is wrong about a cell. It becomes a training case; the map itself isn't overruled."""
        if self.improver is None or self.snapshot is None or not self.snapshot.healthy:
            return None
        shown = self.snapshot.states[cell[1], cell[0]]
        if shown == UNKNOWN:                               # "wrong" could mean either: don't guess
            self._say("That cell is unknown just now. Try again once it is blocked or free")
            return None
        is_floor = bool(shown == BLOCKED)                  # shown blocked, and wrong: so it's floor
        with self._per_lock:
            if not self.improver.collector.add_correction(self.perception, cell, is_floor, self.snapshot.t):
                return None
        what = "table" if is_floor else "an object"
        self._say(f"Noted: cell {cell[0]},{cell[1]} is {what}")
        return what

    def update(self, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        dt = 0.0 if self._last_now is None else max(0.0, now - self._last_now)
        self._last_now = now
        if not self.threaded:
            f = self.source.latest(after=self._last_seq)
            if f is not None:
                self._last_seq = f.seq
                self._new = (f, self._process(f))
        with self._new_lock:
            new, self._new = self._new, None
        if new is not None:
            self._apply(*new, now)
        if not self.paused:
            self._service(now)
            self._acc += dt
            while self._acc >= self.settings.tick_s:
                self._acc -= self.settings.tick_s
                self._tick(now)
            self._service(now)
        else:
            self.sync.watchdog(now)

    def _service(self, now: float) -> None:
        if self.settings.eager:
            before = self.engine.plan_version
            if self.engine.service():
                self._note_plan(now, before)

    def _note_plan(self, now: float, before: int) -> None:
        if self.engine.plan_version != before and self._change_t is not None:
            self.latencies.append(now - self._change_t)
            self._say(f"Rerouted {(now - self._change_t) * 1000:.0f} ms after the camera saw it")
            self._change_t = None

    def set_cut(self, mode: str) -> None:
        self.engine.cut_mode = mode                         # checked by the engine
        self.settings.cut = mode
        self._say(f"Cut: {mode}")

    def set_eager(self, on: bool) -> None:
        self.settings.eager = on
        self._say(f"Eager planning {'on' if on else 'off'}")

    def set_predict(self, on: bool) -> None:
        self.settings.predict = self.sync.predict = on
        self._say(f"Prediction {'on' if on else 'off'}")

    PERCEPTION_OPTIONS = ("lighting", "robot_shadows", "edges", "marker_retry", "learned")

    def toggle_perception(self, option: str) -> bool:
        """Switch one perception option; returns whether it is now on."""
        with self._per_lock:
            p = self.perception.p
            if option == "lighting":
                p = replace(p, lighting="global" if p.lighting == "local" else "local")
            else:
                p = replace(p, **{option: not getattr(p, option)})
            self.perception.p = self.settings.detect = p
        on = self.perception_options().count(option) > 0
        self._say(f"Perception {option.replace('_', ' ')}: {'on' if on else 'off'}")
        return on

    def perception_options(self) -> List[str]:
        p = self.perception.p
        return [o for o in self.PERCEPTION_OPTIONS if (p.lighting == "local" if o == "lighting" else getattr(p, o))]

    @property
    def modes(self) -> str:
        return f"{self.settings.cut} cut, horizon {self.engine.horizon}{', eager' if self.settings.eager else ''}" \
               f"{', predict' if self.settings.predict else ''}"

    def _apply(self, frame, snap: Snapshot, now: float) -> None:
        was_healthy = self.snapshot.healthy if self.snapshot is not None else None
        self.frame, self.snapshot = frame, snap
        self._frame_times.append(frame.t)
        walls_before, dynamic_before = set(self.engine.walls), self.engine.dynamic | self.engine.passing
        rep = self.sync.apply(snap, now)
        if was_healthy is not None and was_healthy != snap.healthy:
            self._say("Camera OK again" if snap.healthy else f"Stop: {snap.note}")
        if rep.added or rep.removed:
            parts = []
            if rep.added:
                parts.append(f"{len(rep.added)} cell{'s' * (len(rep.added) > 1)} blocked")
            if rep.removed:
                parts.append(f"{len(rep.removed)} freed")
            self._say("Camera: " + ", ".join(parts))
        appeared = (self.engine.walls - walls_before) | ((self.engine.dynamic | self.engine.passing) - dynamic_before - walls_before)
        if appeared and self._change_t is None:
            self._change_t = frame.t                     # something new is in the way: time the reroute

    def _guard(self) -> None:
        """Tell perception which cells robots are in or moving into: the model may not free cells beside them."""
        self.perception.guarded_cells = [c for cells in self.engine.occupied().values() for c in cells]

    def _tick(self, now: float) -> None:
        eng = self.engine
        self._guard()
        self.sync.watchdog(now)
        before = eng.plan_version
        eng.tick()
        if eng.plan_version != before:
            self._note_plan(now, before)
        elif self._change_t is not None and now - self._change_t > 2.0 and eng.plan_paths is not None:
            self._change_t = None                            # the plan was still valid: nothing to reroute
        if self.settings.keep_busy:
            self._new_goals(now)

    def shuffle_goals(self) -> None:
        """A new free goal for every robot."""
        eng = self.engine
        for r in self.ids:
            taken = eng.blocked | eng.passing | {g for q, g in eng.goals.items() if q != r} | {p for q, p in eng.pos.items() if q != r}
            free = [(x, y) for y in range(eng.rows) for x in range(eng.cols) if (x, y) not in taken]
            if free:
                eng.set_goal(r, self.rng.choice(free))
        self._change_t = None                            # a replan now is for the goals, not the camera
        self._say("New goals")

    def _new_goals(self, now: float) -> None:
        eng = self.engine
        bad = eng.blocked | eng.passing | set(eng.goals.values())
        for r in self.ids:
            idle = eng.pos[r] == eng.goals[r] and r not in eng.moving
            if not idle:
                self._arrived_at.pop(r, None)
                continue
            t0 = self._arrived_at.setdefault(r, now)
            if now - t0 < self.settings.rest_s:
                continue
            free = [(x, y) for y in range(eng.rows) for x in range(eng.cols)
                    if (x, y) not in bad and (x, y) not in eng.pos.values()]
            if free:
                eng.set_goal(r, self.rng.choice(free))
                self._arrived_at.pop(r, None)
                self._change_t = None
                bad = eng.blocked | eng.passing | set(eng.goals.values())

    # --- what the window shows ------------------------------------------------------------

    @property
    def camera_fps(self) -> float:
        ts = list(self._frame_times)
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0

    def frame_age(self, now: Optional[float] = None) -> float:
        now = self.clock() if now is None else now
        return now - self.frame.t if self.frame is not None else float("inf")

    @property
    def has_reference(self) -> bool:
        return self.perception.reference is not None
