"""The physical setup: the table and its grid, the markers, and the camera model.

Table coordinates are millimetres on the table surface: x along the grid's
columns, y along its rows, origin at the grid's top-left corner. The third axis
points down into the table, so something at height h above the table has z = -h.
That keeps x and y matching the planner's (column, row) cells and the top-down
image (x right, y down).

Defaults describe the 12 × 8 tabletop from PLAN.md with 50 mm cells. They are an
example, not a measurement: the real rig's numbers go in a JSON file
(`TableSpec.load`).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50


def aruco_dictionary():
    return cv2.aruco.getPredefinedDictionary(ARUCO_DICT)


@dataclass
class TableSpec:
    cols: int = 12
    rows: int = 8
    cell_mm: float = 50.0
    corner_ids: Tuple[int, int, int, int] = (0, 1, 2, 3)   # top-left, top-right, bottom-right, bottom-left
    corner_marker_mm: float = 40.0
    corner_offset_mm: float = 32.0           # marker centre this far outside the grid on both axes
    robot_ids: Tuple[int, ...] = tuple(range(10, 30))
    robot_marker_mm: float = 30.0
    robot_height_mm: float = 50.0            # the marker sits on top of the robot
    robot_radius_mm: float = 20.0

    @property
    def width_mm(self) -> float:
        return self.cols * self.cell_mm

    @property
    def height_mm(self) -> float:
        return self.rows * self.cell_mm

    def corner_centres(self) -> Dict[int, Tuple[float, float]]:
        o, w, h = self.corner_offset_mm, self.width_mm, self.height_mm
        tl, tr, br, bl = self.corner_ids
        return {tl: (-o, -o), tr: (w + o, -o), br: (w + o, h + o), bl: (-o, h + o)}

    def corner_points(self) -> Dict[int, np.ndarray]:
        """The four corners of each corner marker in table coordinates (ArUco order: TL, TR, BR, BL)."""
        s = self.corner_marker_mm / 2
        return {i: np.array([[x - s, y - s, 0], [x + s, y - s, 0], [x + s, y + s, 0], [x - s, y + s, 0]],
                            np.float64)
                for i, (x, y) in self.corner_centres().items()}

    def cell_of(self, x_mm: float, y_mm: float) -> Tuple[int, int]:
        return int(np.floor(x_mm / self.cell_mm)), int(np.floor(y_mm / self.cell_mm))

    def inside(self, cell) -> bool:
        return 0 <= cell[0] < self.cols and 0 <= cell[1] < self.rows

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path) -> "TableSpec":
        d = json.loads(Path(path).read_text())
        for k in ("corner_ids", "robot_ids"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


@dataclass
class CameraModel:
    """Pinhole intrinsics plus OpenCV's 5-term lens distortion."""
    K: np.ndarray
    dist: np.ndarray
    size: Tuple[int, int]                    # (width, height) in pixels
    rms_px: float = float("nan")             # calibration reprojection error, if calibrated

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"K": self.K.tolist(), "dist": self.dist.ravel().tolist(),
                                          "size": list(self.size), "rms_px": self.rms_px}, indent=2))

    @classmethod
    def load(cls, path) -> "CameraModel":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["K"], np.float64), np.array(d["dist"], np.float64), tuple(d["size"]),
                   float(d.get("rms_px", "nan")))

    @classmethod
    def typical_webcam(cls, size=(1280, 720)) -> "CameraModel":
        """A plausible 1280×720 webcam: about 70° horizontal field of view, mild barrel distortion."""
        w, h = size
        f = 0.71 * w
        K = np.array([[f, 0, w / 2 + 6], [0, f, h / 2 - 4], [0, 0, 1]], np.float64)
        return cls(K, np.array([-0.12, 0.035, 0.0008, -0.0006, 0.0], np.float64), size)


@dataclass
class Pose:
    """World (table) → camera transform: x_cam = R @ x_world + t."""
    R: np.ndarray
    t: np.ndarray

    @property
    def rvec(self) -> np.ndarray:
        return cv2.Rodrigues(self.R)[0]

    @property
    def centre(self) -> np.ndarray:
        """The camera's position in table coordinates."""
        return -self.R.T @ self.t

    @classmethod
    def from_rvec(cls, rvec, tvec) -> "Pose":
        return cls(cv2.Rodrigues(np.asarray(rvec, np.float64))[0], np.asarray(tvec, np.float64).reshape(3))

    @classmethod
    def looking_down(cls, centre_xy, height_mm, tilt_deg=(0.0, 0.0), yaw_deg=0.0) -> "Pose":
        """A camera at `height_mm` above table point `centre_xy`, optical axis down, then tilted."""
        rx, ry = np.radians(tilt_deg)
        rz = np.radians(yaw_deg)
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        R = Rx @ Ry @ Rz                     # camera axes = table axes (z down) when untilted
        C = np.array([centre_xy[0], centre_xy[1], -float(height_mm)])
        return cls(R, -R @ C)


def project(cam: CameraModel, pose: Pose, pts_world) -> np.ndarray:
    pts = np.asarray(pts_world, np.float64).reshape(-1, 3)
    img, _ = cv2.projectPoints(pts, pose.rvec, pose.t, cam.K, cam.dist)
    return img.reshape(-1, 2)


def pixels_to_plane(cam: CameraModel, pose: Pose, px, height_mm: float = 0.0) -> np.ndarray:
    """Back-project image points onto the horizontal plane at `height_mm` above the table.

    This is the parallax correction: a marker on top of a robot is found where its
    ray meets the plane at the robot's height, not where it would meet the table.
    """
    px = np.asarray(px, np.float64).reshape(-1, 1, 2)
    n = cv2.undistortPoints(px, cam.K, cam.dist).reshape(-1, 2)
    rays = pose.R.T @ np.column_stack([n, np.ones(len(n))]).T      # (3, N) in table coordinates
    C = pose.centre
    s = (-height_mm - C[2]) / rays[2]
    return (C[:, None] + rays * s).T[:, :2]
