"""The sense → update map → replan → move loop, driven by frames.

Every frame goes through perception and the snapshot through MapSync; the engine
ticks every `frames_per_tick` frames (30 fps camera, 10 Hz engine by default).
Used by the replay script, the demo recorder and the end-to-end tests.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional, Tuple

import numpy as np

from . import Snapshot
from .sync import MapSync, SyncReport


@dataclass
class LoopStep:
    t: float
    frame: np.ndarray
    snapshot: Snapshot
    sync: SyncReport
    ticked: bool = False
    report: object = None                    # the engine's StepReport when it ticked
    started: dict = field(default_factory=dict)   # robot -> target cell of moves started this tick
    timings: dict = field(default_factory=dict)   # seconds: perception, sync, tick, total


def run_loop(frames: Iterable[Tuple[float, np.ndarray]], perception, engine, sync: Optional[MapSync] = None,
             frames_per_tick: int = 3) -> Iterator[LoopStep]:
    sync = sync or MapSync(engine)
    for i, (t, frame) in enumerate(frames):
        t0 = time.perf_counter()
        snap = perception.process(frame, t)
        t1 = time.perf_counter()
        rep = sync.apply(snap)
        t2 = time.perf_counter()
        step = LoopStep(t, frame, snap, rep)
        if i % frames_per_tick == 0:
            sync.watchdog(t)
            before = {r: m[2] for r, m in getattr(engine, "moving", {}).items()}
            step.report = engine.tick()
            step.ticked = True
            after = {r: m[2] for r, m in getattr(engine, "moving", {}).items()}
            step.started = {r: c for r, c in after.items() if before.get(r) != c}
        t3 = time.perf_counter()
        step.timings = {"perception": t1 - t0, "sync": t2 - t1, "tick": t3 - t2, "total": t3 - t0}
        yield step
