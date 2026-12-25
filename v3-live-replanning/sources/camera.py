"""A live camera: a capture thread that always holds the newest frame.

Reading frames on demand from `cv2.VideoCapture` returns the oldest frame in the
driver's buffer, which can be several frames stale. Here a thread reads
continuously and keeps only the latest frame, stamped with `time.monotonic()`
when it arrived, so perception always works on the freshest picture and the
loop can tell how old it is.

`device` is a camera index or a stream URL (on WSL2, a USB camera needs
usbipd-win, or stream it from the Windows side). The camera's automatic
exposure, white balance and focus are switched off when the driver allows it,
since a changing exposure looks like a changing table; `settings` reports what
the driver actually accepted.
"""
from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import cv2
import numpy as np


def open_camera(device):
    """`cv2.VideoCapture`, with network video as fresh as possible rather than smooth.

    OpenCV takes these options from the environment when a stream is opened. They are
    set for that moment only: with them, a video file would lose its first frame.
    """
    name = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    if "://" not in str(device) or name in os.environ:
        return cv2.VideoCapture(device)
    os.environ[name] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|timeout;5000000"
    try:
        return cv2.VideoCapture(device)
    finally:
        del os.environ[name]


def without_password(device) -> str:
    """A stream URL fit for the screen, logs and screenshots."""
    return re.sub(r"(?<=//)[^/@]*@", "", str(device))


@dataclass
class Frame:
    seq: int                 # increases by one per frame captured
    t: float                 # time.monotonic() when it was captured
    image: np.ndarray
    objects: Optional[np.ndarray] = None    # virtual table only: which pixels show an object (exact labels)


class CameraSource:
    def __init__(self, device="0", width: int = 1280, height: int = 720, fps: float = 30.0, lock: bool = True,
                 open_fn: Callable = open_camera, reconnect_s: float = 1.0, clock: Callable[[], float] = time.monotonic):
        self.device = int(device) if isinstance(device, str) and device.isdigit() else device
        self.width, self.height, self.fps, self.lock = width, height, fps, lock
        self.open_fn, self.reconnect_s, self.clock = open_fn, reconnect_s, clock
        self.settings: Dict[str, float] = {}
        self.reconnects = 0
        self.failures = 0
        self.captured = 0
        self._latest: Optional[Frame] = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap = None

    # --- device -------------------------------------------------------------------------

    def _open(self) -> bool:
        cap = self.open_fn(self.device)
        if cap is None or not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.lock:
            # V4L2 uses 1 for manual exposure (other backends 0.25); setting both is harmless
            for prop, value in ((cv2.CAP_PROP_AUTO_EXPOSURE, 1), (cv2.CAP_PROP_AUTO_EXPOSURE, 0.25),
                                (cv2.CAP_PROP_AUTO_WB, 0), (cv2.CAP_PROP_AUTOFOCUS, 0)):
                cap.set(prop, value)
        self.settings = {"width": cap.get(cv2.CAP_PROP_FRAME_WIDTH), "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                         "fps": cap.get(cv2.CAP_PROP_FPS), "auto_exposure": cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
                         "auto_wb": cap.get(cv2.CAP_PROP_AUTO_WB), "autofocus": cap.get(cv2.CAP_PROP_AUTOFOCUS),
                         "exposure": cap.get(cv2.CAP_PROP_EXPOSURE)}
        self._cap = cap
        return True

    def _run(self) -> None:
        seq = 0
        while not self._stop.is_set():
            if self._cap is None:
                if not self._open():
                    self._stop.wait(self.reconnect_s)
                    continue
            ok, img = self._cap.read()
            if not ok or img is None:
                self.failures += 1
                self._cap.release()
                self._cap = None
                self.reconnects += 1
                self._stop.wait(self.reconnect_s)
                continue
            seq += 1
            self.captured += 1
            with self._cond:
                self._latest = Frame(seq, self.clock(), img)
                self._cond.notify_all()
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # --- interface ----------------------------------------------------------------------

    def start(self) -> "CameraSource":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest(self, after: int = 0, timeout: float = 0.0) -> Optional[Frame]:
        """The newest frame with seq > `after`, waiting up to `timeout` seconds for one."""
        deadline = self.clock() + timeout
        with self._cond:
            while self._latest is None or self._latest.seq <= after:
                left = deadline - self.clock()
                if left <= 0:
                    return None
                self._cond.wait(left)
            return self._latest

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
