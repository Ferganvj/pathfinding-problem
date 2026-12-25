"""Record a camera session for replay and, later, training data (M7).

    python scripts/record_session.py --device 0 --seconds 30 --lighting "desk lamp, evening"
    python scripts/record_session.py --device http://192.168.1.20:8080/video --seconds 10

--device is a camera index or a stream URL (on WSL2, a USB camera needs
usbipd-win, or stream it from the Windows side; see PLAN.md, Platform). Frames go
to data/sessions/<id>/ as PNGs with timestamps.json and meta.json; replay them
with scripts/replay.py. Untested so far: no camera has been connected yet.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from perception.logger import SessionLogger, camera_settings
from perception.rig import TableSpec
from sources.camera import open_camera, without_password


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0", help="camera index or stream URL")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--every", type=int, default=1, help="keep every n-th frame")
    ap.add_argument("--lighting", default="", help="describe the lighting, for the training data")
    ap.add_argument("--notes", default="")
    ap.add_argument("--camera", help="camera.json in use (its hash is recorded)")
    ap.add_argument("--table", help="table.json in use")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "sessions"))
    args = ap.parse_args(argv)

    dev = int(args.device) if args.device.isdigit() else args.device
    cap = open_camera(dev)
    if not cap.isOpened():
        sys.exit(f"can't open camera {without_password(args.device)}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    table = TableSpec.load(args.table) if args.table else None
    log = SessionLogger(args.out, lighting=args.lighting, notes=args.notes, camera_settings=camera_settings(cap),
                        calibration=args.camera, table=table, every=args.every)
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < args.seconds:
            ok, frame = cap.read()
            if not ok:
                print("camera stopped sending frames", file=sys.stderr)
                break
            log.log(time.monotonic() - t0, frame)
    finally:
        cap.release()
        path = log.close()
    print(f"{len(log.stamps)} frames -> {path}")


if __name__ == "__main__":
    main()
