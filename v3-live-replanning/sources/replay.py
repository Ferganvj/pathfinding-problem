"""Replay recorded frames: a video file or a folder of images, in order, with timestamps."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


class ReplaySource:
    """Frames from `path`: a video file (any format OpenCV reads) or a folder of numbered images.

    Timestamps come from `timestamps.json` in the folder if present (a list of
    seconds, as written by SessionLogger), else from the frame index and `fps`.
    """

    def __init__(self, path, fps: Optional[float] = None):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._fps = fps

    def frames(self) -> Iterator[Tuple[float, np.ndarray]]:
        if self.path.is_dir():
            files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            ts_file = self.path / "timestamps.json"
            stamps = json.loads(ts_file.read_text()) if ts_file.exists() else None
            fps = self._fps or 30.0
            for i, p in enumerate(files):
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"can't read image {p}")
                yield (float(stamps[i]) if stamps and i < len(stamps) else i / fps), img
            return
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise ValueError(f"can't open video {self.path}")
        fps = self._fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                yield i / fps, img
                i += 1
        finally:
            cap.release()

    def __iter__(self):
        return self.frames()


class SynthSource:
    """Frames rendered from a list of scenes (perception/synth.py), at `fps`."""

    def __init__(self, renderer, scenes: Sequence, fps: float = 30.0):
        self.renderer, self.scenes, self.fps = renderer, list(scenes), fps

    def frames(self) -> Iterator[Tuple[float, np.ndarray]]:
        for i, sc in enumerate(self.scenes):
            yield i / self.fps, self.renderer.render(sc)

    def __iter__(self):
        return self.frames()


def write_video(path, frames: Sequence[np.ndarray], fps: float = 30.0, codec: str = "MJPG") -> Path:
    """Write frames to a video file (MJPG in .avi works with every OpenCV build)."""
    path = Path(path)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
    if not vw.isOpened():
        raise ValueError(f"can't write {path} with codec {codec}")
    for f in frames:
        vw.write(f)
    vw.release()
    return path
