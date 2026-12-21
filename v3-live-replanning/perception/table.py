"""Where the table is in the image: the pose from its corner markers, and the top-down view.

The pose comes from every corner of every visible corner marker (4 points per
marker) with `solvePnPRansac`, so one misread marker is outvoted. A healthy pose
needs at least three markers. The pose is locked while it stays within a pixel
of the previous one, so noise in the estimate doesn't shake the top-down view;
a larger, lasting change means the camera moved, and the new pose is adopted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .rig import CameraModel, Pose, TableSpec, project


@dataclass
class PoseResult:
    pose: Optional[Pose]
    markers: int                     # corner markers used
    rms_px: float
    healthy: bool
    moved: bool = False              # a new pose was adopted this frame


class TableTracker:
    def __init__(self, spec: TableSpec, cam: CameraModel, min_markers: int = 3, max_rms_px: float = 2.0,
                 lock_px: float = 1.0, move_frames: int = 3):
        self.spec, self.cam = spec, cam
        self.min_markers, self.max_rms_px = min_markers, max_rms_px
        self.lock_px, self.move_frames = lock_px, move_frames
        self.pose: Optional[Pose] = None
        self._away = 0
        pts = spec.corner_points()
        self._check_pts = np.concatenate([pts[i] for i in spec.corner_ids])

    def update(self, corners: Dict[int, np.ndarray]) -> PoseResult:
        """`corners`: marker id → its 4 image corners, for the corner markers seen this frame."""
        spec_pts = self.spec.corner_points()
        seen = [i for i in self.spec.corner_ids if i in corners]
        if len(seen) < self.min_markers:
            return PoseResult(self.pose, len(seen), float("nan"), False)
        obj = np.concatenate([spec_pts[i] for i in seen]).astype(np.float64)
        img = np.concatenate([np.asarray(corners[i], np.float64).reshape(4, 2) for i in seen])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.cam.K, self.cam.dist, reprojectionError=3.0,
                                                 flags=cv2.SOLVEPNP_IPPE)
        if not ok or inl is None or len(inl) < 4:
            return PoseResult(self.pose, len(seen), float("nan"), False)
        # RANSAC's own model comes from a minimal sample, so a good point can land just
        # outside its threshold. Refine on its inliers, then decide inliers again against
        # the refined pose (and refine once more on those).
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl.ravel()], img[inl.ravel()], self.cam.K, self.cam.dist, rvec, tvec)
        good = np.linalg.norm(project(self.cam, Pose.from_rvec(rvec, tvec), obj) - img, axis=1) < 3.0
        if good.sum() < 4 * self.min_markers:
            return PoseResult(self.pose, len(seen), float("nan"), False)
        rvec, tvec = cv2.solvePnPRefineLM(obj[good], img[good], self.cam.K, self.cam.dist, rvec, tvec)
        new = Pose.from_rvec(rvec, tvec)
        err = project(self.cam, new, obj[good]) - img[good]
        rms = float(np.sqrt((err ** 2).sum(1).mean()))
        if rms > self.max_rms_px:
            return PoseResult(self.pose, len(seen), rms, False)
        moved = False
        if self.pose is None:
            self.pose, moved = new, True
        else:
            shift = np.abs(project(self.cam, new, self._check_pts) - project(self.cam, self.pose, self._check_pts))
            if shift.max() <= self.lock_px:
                self._away = 0
            else:
                self._away += 1
                if self._away >= self.move_frames:
                    self.pose, moved, self._away = new, True, 0
        return PoseResult(self.pose, len(seen), rms, True, moved)


def topdown_maps(spec: TableSpec, cam: CameraModel, pose: Pose, px_per_mm: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Remap tables for a top-down image of the grid area, `px_per_mm` pixels per millimetre.

    Each top-down pixel is a point on the table; it is projected through the lens
    (distortion included), so undistorting and warping happen in one `cv2.remap`.
    """
    w, h = int(round(spec.width_mm * px_per_mm)), int(round(spec.height_mm * px_per_mm))
    xs, ys = np.meshgrid((np.arange(w) + 0.5) / px_per_mm, (np.arange(h) + 0.5) / px_per_mm)
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)
    img = project(cam, pose, pts).reshape(h, w, 2).astype(np.float32)
    return img[..., 0].copy(), img[..., 1].copy()
