"""CameraSource with a fake capture device: newest frame only, timestamps, reconnects."""
import threading
import time

import numpy as np

from sources.camera import CameraSource


class FakeCapture:
    """Behaves like cv2.VideoCapture: frames numbered in their first pixel, at `fps`."""
    instances = []

    def __init__(self, device, fps=200.0, fail_after=None):
        self.fps, self.fail_after = fps, fail_after
        self.n = 0
        self.opened = True
        self.props = {}
        FakeCapture.instances.append(self)

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        return self.props.get(prop, 0.0)

    def read(self):
        time.sleep(1 / self.fps)
        if self.fail_after is not None and self.n >= self.fail_after:
            return False, None
        self.n += 1
        img = np.zeros((4, 4, 3), np.uint8)
        img[0, 0, 0] = self.n % 256
        return True, img

    def release(self):
        self.opened = False


def test_only_the_newest_frame_is_kept():
    cam = CameraSource("0", open_fn=lambda d: FakeCapture(d, fps=500)).start()
    try:
        first = cam.latest(timeout=1.0)
        time.sleep(0.05)
        later = cam.latest(after=first.seq, timeout=1.0)
        assert later.seq > first.seq + 5                 # frames in between were dropped, not queued
        assert later.t >= first.t
        assert cam.latest(after=later.seq + 10_000, timeout=0.01) is None
    finally:
        cam.stop()


def test_camera_settings_are_requested_and_reported():
    caps = []
    cam = CameraSource("2", width=640, height=480, open_fn=lambda d: caps.append(FakeCapture(d)) or caps[-1]).start()
    try:
        assert cam.latest(timeout=1.0) is not None
        assert cam.device == 2 and cam.settings["width"] == 640 and cam.settings["autofocus"] == 0
    finally:
        cam.stop()


def test_a_camera_that_fails_is_reopened():
    made = []

    def open_fn(d):
        made.append(FakeCapture(d, fps=500, fail_after=3 if not made else None))
        return made[-1]

    cam = CameraSource("0", open_fn=open_fn, reconnect_s=0.01).start()
    try:
        deadline = time.monotonic() + 2
        while cam.reconnects < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        f = cam.latest(after=3, timeout=1.0)            # the first device gave frames 1-3, then failed
        assert f is not None and cam.reconnects == 1 and len(made) == 2
    finally:
        cam.stop()


def test_a_camera_that_never_opens_gives_no_frames():
    class Closed(FakeCapture):
        def isOpened(self):
            return False

    cam = CameraSource("0", open_fn=Closed, reconnect_s=0.01).start()
    try:
        assert cam.latest(timeout=0.1) is None
    finally:
        cam.stop()
    assert not any(t.name == "camera" and t.is_alive() for t in threading.enumerate())


def test_flash_latency_is_measured_from_flip_to_frame():
    from live.latency import flash_latencies, summary
    rng = np.random.default_rng(1)
    delay, frame_dt = 0.085, 1 / 30
    flips, t, level = [], 1.0, 0
    for _ in range(20):
        t += rng.uniform(0.4, 0.9)
        level = 1 - level
        flips.append((t, level))

    def shown(at):                                     # what the screen showed `delay` before the frame arrived
        lv = 0
        for tf, l in flips:
            if tf <= at - delay:
                lv = l
        return lv
    samples = [(k * frame_dt, 30 + 180 * shown(k * frame_dt) + rng.normal(0, 3)) for k in range(int(t / frame_dt) + 30)]
    lat = flash_latencies(flips, samples)
    assert len(lat) == 20
    assert all(delay <= x <= delay + frame_dt + 1e-9 for x in lat)   # the delay, plus up to one frame of waiting
    assert "20 flips" in summary(lat)
    assert flash_latencies(flips, [(k * frame_dt, 100.0) for k in range(300)]) == []
