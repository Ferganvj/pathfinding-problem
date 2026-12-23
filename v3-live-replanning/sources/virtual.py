"""A virtual table: the rendered rig (perception/synth.py) running live, in place of a camera.

It behaves like CameraSource (`start`, `stop`, `latest`), but its scene can be
changed while it runs: place and remove boxes, move a hand, cover corner
markers, dim the light. That lets the live app, and the M5 checks, run before
any hardware exists. `delay_s` holds each frame back before it is handed out,
to stand in for a real camera's exposure and transfer time.

`capture()` renders one frame on the spot, for tests that step time themselves.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import replace
from typing import Callable, Deque, List, Optional

from perception.scenario import COLOURS
from perception.synth import Box, Hand, Realism, Renderer, Robot, Scene

from .camera import Frame


class VirtualTable:
    def __init__(self, renderer: Renderer, fps: float = 30.0, delay_s: float = 0.0,
                 clock: Callable[[], float] = time.monotonic):
        self.renderer, self.fps, self.delay_s, self.clock = renderer, fps, delay_s, clock
        self.scene = Scene()
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending: Deque[Frame] = deque()
        self._latest: Optional[Frame] = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.settings = {"width": renderer.cam.size[0], "height": renderer.cam.size[1], "fps": fps, "virtual": 1}
        self.box_colour = "cardboard"                      # see perception/scenario.py COLOURS

    # --- the scene -------------------------------------------------------------------------

    def place_box(self, x: float, y: float, size: float = 60.0, height: float = 40.0) -> Box:
        b = Box(x - size / 2, y - size / 2, x + size / 2, y + size / 2, height, COLOURS[self.box_colour][0])
        with self._lock:
            self.scene = replace(self.scene, boxes=self.scene.boxes + [b])
        return b

    def remove_box_at(self, x: float, y: float) -> bool:
        with self._lock:
            keep = [b for b in self.scene.boxes if not (b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1)]
            changed = len(keep) != len(self.scene.boxes)
            self.scene = replace(self.scene, boxes=keep)
        return changed

    def set_hand(self, x: Optional[float], y: Optional[float] = None, height: float = 110.0) -> None:
        with self._lock:
            hands: List[Hand] = [] if x is None else [Hand(x, y, height)]
            self.scene = replace(self.scene, hands=hands)

    def cover_corners(self, *ids: int) -> None:
        with self._lock:
            self.scene = replace(self.scene, cover_corners=tuple(ids))

    def set_robots(self, robots: List[Robot]) -> None:
        """Real (camera-seen) robots on the table; the engine's robots stay virtual."""
        with self._lock:
            self.scene = replace(self.scene, robots=list(robots))

    def set_gain(self, gain: float) -> None:
        with self._lock:
            self.scene = replace(self.scene, gain=gain)

    def cycle_box_colour(self) -> str:
        """Next colour for boxes put down from now on: cardboard, grey, table-like."""
        names = list(COLOURS)
        self.box_colour = names[(names.index(self.box_colour) + 1) % len(names)]
        return self.box_colour

    @property
    def realism(self) -> Realism:
        return self.renderer.realism

    def set_realism(self, realism: Realism) -> None:
        with self._lock:
            self.renderer.realism = realism

    def toggle_effect(self, effect: str) -> bool:
        """Switch one realism effect (Realism.EFFECTS) on or off; returns whether it is now on."""
        with self._lock:
            self.renderer.realism = self.renderer.realism.toggled(effect)
            return effect in self.renderer.realism.active()

    # --- frames ----------------------------------------------------------------------------

    def capture(self, t: Optional[float] = None) -> Frame:
        """Render the current scene now and queue it (handed out after `delay_s`)."""
        with self._lock:
            scene = self.scene
        with self._lock:                                   # realism can change from the UI thread
            img = self.renderer.render(scene)
            objects = self.renderer.last_objects
        with self._cond:
            self._seq += 1
            f = Frame(self._seq, self.clock() if t is None else t, img, objects)
            self._pending.append(f)
            self._release()
            self._cond.notify_all()
        return f

    def _release(self) -> None:
        now = self.clock()
        while self._pending and now - self._pending[0].t >= self.delay_s - 1e-9:
            self._latest = self._pending.popleft()

    def _run(self) -> None:
        period = 1.0 / self.fps
        nxt = self.clock()
        while not self._stop.is_set():
            self.capture()
            nxt += period
            wait = nxt - self.clock()
            if wait > 0:
                self._stop.wait(wait)
            else:
                nxt = self.clock()                        # rendering fell behind: don't try to catch up

    def start(self) -> "VirtualTable":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="virtual-table", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest(self, after: int = 0, timeout: float = 0.0) -> Optional[Frame]:
        deadline = self.clock() + timeout
        with self._cond:
            while True:
                self._release()
                if self._latest is not None and self._latest.seq > after:
                    return self._latest
                left = deadline - self.clock()
                if left <= 0:
                    return None
                self._cond.wait(min(left, 0.005))

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
