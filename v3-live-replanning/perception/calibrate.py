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
