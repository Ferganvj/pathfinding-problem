"""Lens calibration with a printed ChArUco board.

Print the board from `board_image()` (scripts/calibrate.py writes it), photograph
it 15–30 times at different angles and distances across the whole view, then
`calibrate()` returns the camera model. ChArUco is used rather than a plain
chessboard because each corner is identified by its markers, so a partly visible
board still counts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .rig import CameraModel, aruco_dictionary

# 7 × 5 squares of 30 mm (21 × 15 cm: fits on A4 with a margin). Marker ids 0-16 overlap
# the table's corner ids, which is harmless: the board and the table are never in one image.
BOARD_SQUARES = (7, 5)
BOARD_SQUARE_MM = 30.0
BOARD_MARKER_MM = 22.0


def board():
    return cv2.aruco.CharucoBoard(BOARD_SQUARES, BOARD_SQUARE_MM, BOARD_MARKER_MM, aruco_dictionary())


def board_size_mm() -> Tuple[float, float]:
    return BOARD_SQUARES[0] * BOARD_SQUARE_MM, BOARD_SQUARES[1] * BOARD_SQUARE_MM


def board_image(px_per_mm: float = 10.0) -> np.ndarray:
    """The board as an image at `px_per_mm` (10 = about 254 dpi); print it at 100 % scale."""
    w, h = board_size_mm()
    return board().generateImage((int(w * px_per_mm), int(h * px_per_mm)), marginSize=0, borderBits=1)


class Photographer:
    """Picks calibration photos out of a video: sharp, with enough of the board in view, and
    each from a clearly different position, so that together they cover the picture."""

    def __init__(self, want: int = 20, min_corners: int = 12, min_sharp: float = 60.0, still_px: float = 3.0):
        self.want, self.min_corners, self.min_sharp, self.still_px = want, min_corners, min_sharp, still_px
        self.taken: List[np.ndarray] = []
        self._views: List[np.ndarray] = []
        self._before = None
        self._det = cv2.aruco.CharucoDetector(board())
        self.corners = None                                  # the board's corners in the last frame, for drawing

    @property
    def done(self) -> bool:
        return len(self.taken) >= self.want

    def offer(self, frame: np.ndarray) -> str:
        """Look at one frame and keep it if it is useful. Returns what to tell the person."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = self._det.detectBoard(gray)
        self.corners = corners
        before, self._before = self._before, None
        if ids is None or len(ids) < self.min_corners:
            return "show the whole board"
        pts, ids = corners.reshape(-1, 2), ids.ravel()
        self._before = dict(zip(ids.tolist(), pts))
        if before is None:
            return "hold still"
        moved = [np.hypot(*(p - before[i])) for i, p in self._before.items() if i in before]
        if not moved or np.median(moved) > self.still_px:
            return "hold still"
        x0, y0 = np.maximum(pts.min(0).astype(int), 0)
        x1, y1 = pts.max(0).astype(int) + 1
        if cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var() < self.min_sharp:
            return "blurry: hold still, or refocus"
        # where the board is, how large, and how tilted: the outer corners say all three
        H, _ = cv2.findHomography(board().getChessboardCorners()[ids][:, :2], pts)
        if H is None:
            return "show the whole board"
        w, h = board_size_mm()
        view = cv2.perspectiveTransform(np.array([[[0, 0], [w, 0], [w, h], [0, h]]], np.float64), H)[0]
        if any(np.abs(view - v).mean() < 0.035 * gray.shape[1] for v in self._views):
            return "good, now move or tilt the board"
        self._views.append(view)
        self.taken.append(frame.copy())
        return f"photo {len(self.taken)} of {self.want}"


@dataclass
class CalibrationResult:
    camera: CameraModel
    rms_px: float
    views_used: int
    views_rejected: int


def calibrate(images: Sequence[np.ndarray], min_corners: int = 8) -> CalibrationResult:
    """Calibrate from photos of the board. Views with fewer than `min_corners` corners are skipped."""
    b = board()
    det = cv2.aruco.CharucoDetector(b)
    obj_pts: List[np.ndarray] = []
    img_pts: List[np.ndarray] = []
    size = None
    rejected = 0
    for img in images:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is not None and size != gray.shape[::-1]:
            raise ValueError(f"the photos have different sizes ({size[0]}×{size[1]} and {gray.shape[1]}×{gray.shape[0]}): "
                             "take them all from the same stream")
        size = gray.shape[::-1]
        corners, ids, _, _ = det.detectBoard(gray)
        if ids is None or len(ids) < min_corners:
            rejected += 1
            continue
        o, i = b.matchImagePoints(corners, ids)
        obj_pts.append(o.astype(np.float32))
        img_pts.append(i.astype(np.float32))
    if len(obj_pts) < 4:
        raise ValueError(f"only {len(obj_pts)} usable views of the board; need at least 4 (aim for 15+)")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    cam = CameraModel(K, dist.ravel()[:5].astype(np.float64), tuple(size), float(rms))
    return CalibrationResult(cam, float(rms), len(obj_pts), rejected)
