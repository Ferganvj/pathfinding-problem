"""Map sources: where frames, and from them snapshots, come from.

Every source yields `(t, frame)` pairs; `Perception.process` turns a frame into a
snapshot. Only the source changes from milestone to milestone:
- ReplaySource: a recorded video file or a folder of images (M4, tests).
- SynthSource: frames rendered from a scripted scene (tests and the demo, until real clips exist).
- CameraSource: a live camera (M5).
"""
from .replay import ReplaySource, SynthSource

__all__ = ["ReplaySource", "SynthSource"]
