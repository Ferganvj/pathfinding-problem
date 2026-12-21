"""Set up the camera rig: print the boards, calibrate the lens, take the reference photo.

    python scripts/calibrate.py board  --out board.png          # ChArUco board, print at 100 %
    python scripts/calibrate.py markers --out markers.png       # table corner markers and robot markers
    python scripts/calibrate.py camera --images photos/ --out camera.json
    python scripts/calibrate.py table  --out table.json         # write the example table spec to edit
    python scripts/calibrate.py reference clip_or_folder --camera camera.json [--table table.json] --out reference.png

`camera` needs 15–30 photos of the printed board from different angles and
distances, covering the whole view. `reference` takes the median of the first
--frames frames of an empty table (no robots, nothing moving).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from perception.calibrate import BOARD_SQUARE_MM, board_image, board_size_mm, calibrate
from perception.rig import CameraModel, TableSpec, aruco_dictionary


def cmd_board(a):
    img = board_image(a.px_per_mm)
    cv2.imwrite(a.out, img)
    w, h = board_size_mm()
    print(f"{a.out}: {w:.0f} × {h:.0f} mm board, {BOARD_SQUARE_MM:.0f} mm squares. Print at 100 % "
          f"({a.px_per_mm * 25.4:.0f} dpi) and check one square with a ruler.")


def cmd_markers(a):
    spec = TableSpec.load(a.table) if a.table else TableSpec()
    k = a.px_per_mm
    d = aruco_dictionary()
    tiles = []
    for mid in spec.corner_ids:
        tiles.append((mid, cv2.aruco.generateImageMarker(d, mid, int(spec.corner_marker_mm * k)), "corner"))
    for mid in spec.robot_ids[: a.robots]:
        tiles.append((mid, cv2.aruco.generateImageMarker(d, mid, int(spec.robot_marker_mm * k)), "robot"))
    pad = int(15 * k)
    cell = max(t.shape[0] for _, t, _ in tiles) + 2 * pad
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * cell, cols * cell), 255, np.uint8)
    for i, (mid, t, kind) in enumerate(tiles):
        y, x = (i // cols) * cell + pad, (i % cols) * cell + pad
        sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
        cv2.putText(sheet, f"{kind} {mid}", (x, y + t.shape[0] + int(9 * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.25 * k, 0, max(1, int(k / 4)))
    cv2.imwrite(a.out, sheet)
    print(f"{a.out}: corner markers {spec.corner_marker_mm:.0f} mm, robot markers {spec.robot_marker_mm:.0f} mm "
          f"at 100 % ({k * 25.4:.0f} dpi). Corner order: top-left, top-right, bottom-right, bottom-left = {spec.corner_ids}.")


def cmd_camera(a):
    folder = Path(a.images)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files]
    res = calibrate([i for i in imgs if i is not None])
    res.camera.save(a.out)
    print(f"{a.out}: {res.views_used} views used, {res.views_rejected} skipped, reprojection error {res.rms_px:.2f} px")
    if res.rms_px > 1.0:
        print("  that's high: retake blurry photos, and check the board was printed at 100 %")


def cmd_table(a):
    TableSpec().save(a.out)
    print(f"{a.out}: the example 12 × 8 rig with 50 mm cells; edit it to match yours")


def cmd_reference(a):
    from perception.pipeline import Perception
    from sources.replay import ReplaySource
    spec = TableSpec.load(a.table) if a.table else TableSpec()
    per = Perception(spec, CameraModel.load(a.camera))
    frames = []
    for _, f in ReplaySource(a.clip):
        frames.append(f)
        if len(frames) >= a.frames:
            break
    ok, why = per.capture_reference(frames)
    print(why)
    if not ok:
        sys.exit(1)
    cv2.imwrite(a.out, per.reference_bgr)
    print(f"{a.out}: top-down reference, {per.reference_bgr.shape[1]} × {per.reference_bgr.shape[0]} px")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("board"); p.add_argument("--out", default="board.png"); p.add_argument("--px-per-mm", type=float, default=10)
    p.set_defaults(fn=cmd_board)
    p = sub.add_parser("markers"); p.add_argument("--out", default="markers.png"); p.add_argument("--table")
    p.add_argument("--robots", type=int, default=8); p.add_argument("--px-per-mm", type=float, default=10)
    p.set_defaults(fn=cmd_markers)
    p = sub.add_parser("camera"); p.add_argument("--images", required=True); p.add_argument("--out", default="camera.json")
    p.set_defaults(fn=cmd_camera)
    p = sub.add_parser("table"); p.add_argument("--out", default="table.json"); p.set_defaults(fn=cmd_table)
    p = sub.add_parser("reference"); p.add_argument("clip"); p.add_argument("--camera", required=True)
    p.add_argument("--table"); p.add_argument("--frames", type=int, default=10); p.add_argument("--out", default="reference.png")
    p.set_defaults(fn=cmd_reference)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
