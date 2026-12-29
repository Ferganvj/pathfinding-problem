"""Walks: depth pictures with the camera's pose, read from and written to disk.

The file layout is the one the free iPhone app Stray Scanner records
(github.com/strayrobots/scanner, docs/format.md):

    odometry.csv      one line per frame: time, position (m), rotation, focal lengths
    depth/000000.png  16-bit, millimetres, 256 × 192
    confidence/…      8-bit, 0 (low) to 2 (high)
    rgb.mp4           the colour video, whose size the focal lengths refer to

World axes: metres, y up, the origin where the recording started. Camera axes: x right,
y down, z forward (the app turns ARKit's camera axes into these before it writes them).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple

import cv2
import numpy as np


@dataclass
class WalkFrame:
    t: float
    depth: np.ndarray                    # (H, W) float32, metres along the viewing axis; 0 = no reading
    confidence: np.ndarray               # (H, W) uint8: 0, 1 or 2
    K: np.ndarray                        # 3 × 3, for the depth picture's size
    R: np.ndarray                        # 3 × 3, camera axes → world axes
    p: np.ndarray                        # camera position in the world, metres
    image: Optional[np.ndarray] = None   # colour picture, only for showing
    picture: Optional[np.ndarray] = None # the video's picture, RGB, the way round the depth picture is
    real: bool = False                   # from a recording rather than the renderer


def quaternion_to_matrix(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """(x, y, z, w). Takes the largest component first, so no rotation is badly conditioned."""
    t = np.trace(R)
    d = [R[0, 0], R[1, 1], R[2, 2], t]
    i = int(np.argmax(d))
    if i == 3:
        q = [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 1 + t]
    else:
        j, k = (i + 1) % 3, (i + 2) % 3
        q = [0.0] * 4
        q[i] = 1 + R[i, i] - R[j, j] - R[k, k]
        q[j] = R[j, i] + R[i, j]
        q[k] = R[k, i] + R[i, k]
        q[3] = R[k, j] - R[j, k]
    return np.array(q) / np.linalg.norm(q)


class StrayWalk:
    """A recorded walk. `every=3` reads each third frame (the app records up to 60 a second)."""

    def __init__(self, folder, every: int = 1):
        self.folder = Path(folder)
        self.every = max(1, every)
        path = self.folder / "odometry.csv"
        if not path.exists():
            raise FileNotFoundError(f"{self.folder} has no odometry.csv, so it isn't a Stray Scanner recording")
        with open(path, newline="") as f:
            self.rows = [{k.strip(): v.strip() for k, v in r.items() if k and v is not None}
                         for r in csv.DictReader(f)]
        if not self.rows:
            raise ValueError(f"{path} lists no frames")
        need = {"timestamp", "frame", "x", "y", "z", "qx", "qy", "qz", "qw"}
        if need - set(self.rows[0]):
            raise ValueError(f"{path} lacks the columns {', '.join(sorted(need - set(self.rows[0])))}")
        self._matrix = None
        if "fx" not in self.rows[0]:                     # recordings from older versions of the app
            m = self.folder / "camera_matrix.csv"
            if not m.exists():
                raise ValueError("the recording has no focal length: no fx column and no camera_matrix.csv")
            self._matrix = np.loadtxt(m, delimiter=",")
        self.image_size = self._image_size()

    def _intrinsics(self, r) -> Tuple[float, float, float, float]:
        if self._matrix is not None:
            m = self._matrix
            return m[0, 0], m[1, 1], m[0, 2], m[1, 2]
        return tuple(float(r[k]) for k in ("fx", "fy", "cx", "cy"))

    def _image_size(self) -> Tuple[int, int]:
        video = self.folder / "rgb.mp4"
        if video.exists():
            cap = cv2.VideoCapture(str(video))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if w > 0 and h > 0:
                return max(w, h), min(w, h)              # the sensor's own picture is always wide
        _, _, cx, cy = self._intrinsics(self.rows[0])    # the centre is close to half the size
        return int(round(2 * cx / 32) * 32), int(round(2 * cy / 32) * 32)

    def __len__(self) -> int:
        return (len(self.rows) + self.every - 1) // self.every

    def _pictures(self) -> Iterator[Optional[np.ndarray]]:
        """The video's pictures in order: the app writes one for each line of odometry.csv."""
        cap = cv2.VideoCapture(str(self.folder / "rgb.mp4"))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        try:
            for i in range(len(self.rows)):
                if not cap.grab():
                    return
                if i % self.every == 0:
                    ok, img = cap.retrieve()
                    yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if ok else None
        finally:
            cap.release()

    def frames(self, video: bool = False) -> Iterator[WalkFrame]:
        """Frames whose depth picture is missing or damaged are skipped.

        With `video`, each frame carries its colour picture.
        """
        if video and not (self.folder / "rgb.mp4").exists():
            raise FileNotFoundError(f"{self.folder} has no rgb.mp4, so there is no video to draw on")
        pictures = self._pictures() if video else None
        for r in self.rows[::self.every]:
            picture = next(pictures, None) if video else None
            name = f"{int(r['frame']):06d}.png"
            depth = cv2.imread(str(self.folder / "depth" / name), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.ndim != 2:
                continue
            conf = cv2.imread(str(self.folder / "confidence" / name), cv2.IMREAD_UNCHANGED)
            if conf is None or conf.shape != depth.shape:
                conf = np.full(depth.shape, 2, np.uint8)
            h, w = depth.shape
            sx, sy = w / self.image_size[0], h / self.image_size[1]
            fx, fy, cx, cy = self._intrinsics(r)
            yield WalkFrame(t=float(r["timestamp"]), depth=depth.astype(np.float32) / 1000.0, confidence=conf,
                            K=np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1.0]]),
                            R=quaternion_to_matrix([float(r[k]) for k in ("qx", "qy", "qz", "qw")]),
                            p=np.array([float(r[k]) for k in ("x", "y", "z")]), picture=picture, real=True)


def write_stray(folder, frames: Iterable[WalkFrame], image_size: Tuple[int, int] = (1920, 1440)) -> int:
    """Save a walk in Stray Scanner's layout, without the colour video. Returns the number of frames."""
    folder = Path(folder)
    for sub in ("depth", "confidence"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    with open(folder / "odometry.csv", "w", newline="") as f:
        f.write("timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, "
                "distortion_center_x, distortion_center_y\n")
        for n, fr in enumerate(frames, 1):
            name = f"{n - 1:06d}"
            h, w = fr.depth.shape
            sx, sy = image_size[0] / w, image_size[1] / h
            mm = np.clip(np.rint(fr.depth * 1000), 0, 65535).astype(np.uint16)
            cv2.imwrite(str(folder / "depth" / f"{name}.png"), mm)
            cv2.imwrite(str(folder / "confidence" / f"{name}.png"), fr.confidence)
            q = matrix_to_quaternion(fr.R)
            v = [*fr.p, *q, fr.K[0, 0] * sx, fr.K[1, 1] * sy, fr.K[0, 2] * sx, fr.K[1, 2] * sy]
            f.write(f"{fr.t}, {name}, " + ", ".join(f"{x:.9g}" for x in v) + ", , \n")
    return n
