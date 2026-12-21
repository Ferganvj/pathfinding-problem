"""Map sources: where frames, and from them snapshots, come from.

Every source yields `(t, frame)` pairs; `Perception.process` turns a frame into a
snapshot. Only the source changes from milestone to milestone:
- ReplaySource: a recorded video file or a folder of images (M4, tests).
- SynthSource: frames rendered from a scripted scene (tests and the demo, until real clips exist).
- CameraSource: a live camera, newest frame only (M5).
- VirtualTable: the rendered rig running live, changed by mouse or test (M5, before hardware).
"""
from .camera import CameraSource, Frame
from .replay import ReplaySource, SynthSource
from .virtual import VirtualTable

__all__ = ["CameraSource", "Frame", "ReplaySource", "SynthSource", "VirtualTable"]
