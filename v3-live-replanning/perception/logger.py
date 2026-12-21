"""Log camera sessions to disk, with the metadata M7's training data needs.

A session is a folder of numbered PNG frames, `timestamps.json` (seconds, one per
frame) and `meta.json`: session id, when, lighting, camera settings, which
calibration and table spec were in use, and free-form notes. ReplaySource reads
the folder back, so every logged session is also a replayable clip.

Sessions go under `data/sessions/`, which git ignores: recordings can show
people, and raw video stays out of the public repository (PLAN.md, Security).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .rig import TableSpec


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SessionLogger:
    def __init__(self, root, session: Optional[str] = None, lighting: str = "", notes: str = "",
                 camera_settings: Optional[Dict] = None, calibration: Optional[str] = None,
                 table: Optional[TableSpec] = None, every: int = 1):
        self.session = session or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = Path(root) / self.session
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f"{self.dir} already holds a session")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every = max(1, every)
        self.stamps: List[float] = []
        self._seen = 0
        self.meta = {
            "session": self.session,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "lighting": lighting,
            "notes": notes,
            "camera_settings": camera_settings or {},
            "calibration": {"file": Path(calibration).name, "sha256": file_sha256(calibration)} if calibration else None,
            "table": asdict(table) if table else None,
            "opencv": cv2.__version__,
        }

    def log(self, t: float, frame: np.ndarray) -> bool:
        """Save every `every`-th frame. Returns True if this one was saved."""
        self._seen += 1
        if (self._seen - 1) % self.every:
            return False
        if not cv2.imwrite(str(self.dir / f"{len(self.stamps):06d}.png"), frame):
            raise OSError(f"can't write frames to {self.dir}")
        self.stamps.append(float(t))
        return True

    def close(self) -> Path:
        self.meta["frames"] = len(self.stamps)
        self.meta["duration_s"] = round(self.stamps[-1] - self.stamps[0], 3) if len(self.stamps) > 1 else 0.0
        (self.dir / "timestamps.json").write_text(json.dumps(self.stamps))
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))
        return self.dir

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def camera_settings(cap: "cv2.VideoCapture") -> Dict[str, float]:
    """The settings a capture device reports (values a driver doesn't support come back as 0 or -1)."""
    props = {"width": cv2.CAP_PROP_FRAME_WIDTH, "height": cv2.CAP_PROP_FRAME_HEIGHT, "fps": cv2.CAP_PROP_FPS,
             "exposure": cv2.CAP_PROP_EXPOSURE, "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
             "gain": cv2.CAP_PROP_GAIN, "brightness": cv2.CAP_PROP_BRIGHTNESS, "focus": cv2.CAP_PROP_FOCUS,
             "autofocus": cv2.CAP_PROP_AUTOFOCUS, "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE}
    return {k: float(cap.get(v)) for k, v in props.items()}
