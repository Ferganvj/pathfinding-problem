"""Set up the camera rig: print the boards, calibrate the lens, take the reference photo.

    python scripts/calibrate.py sheets --out sheets.pdf          # everything to print, A4, print at 100 %
    python scripts/calibrate.py photos --device URL --out photos/   # takes calibration photos from the stream
    python scripts/calibrate.py camera --images photos/ --out camera.json
    python scripts/calibrate.py check --device URL --camera camera.json   # is the rig ready?
    python scripts/calibrate.py table  --out table.json         # write the example table spec to edit
    python scripts/calibrate.py reference clip_or_folder --camera camera.json [--table table.json] --out reference.png
    python scripts/calibrate.py board / markers                  # the same sheets as PNG images

docs/iphone.md walks through all of it with an iPhone.

`camera` needs 15–30 photos of the printed board from different angles and
distances, covering the whole view, taken through the very stream the live window
will use: another app or resolution crops the picture differently. `reference` takes the median of the first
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


def cmd_sheets(a):
    from perception.sheets import save_pdf
    n = save_pdf(a.out, TableSpec.load(a.table) if a.table else TableSpec(), a.robots)
    print(f"{a.out}: {n} A4 pages. Print at 100 % (\"actual size\"), then check the 100 mm bar on each page with a ruler.")


def _open(device):
    from sources.camera import CameraSource, without_password
    src = CameraSource(device).start()
    f = src.latest(timeout=10.0)
    if f is None:
        src.stop()
        sys.exit(f"no picture from {without_password(device)}. Is the app streaming, is the address right, and are phone "
                 "and computer on the same Wi-Fi?")
    return src, f


def cmd_photos(a):
    """A window with the live picture; photos are taken by themselves."""
    import os
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame
    from perception.calibrate import Photographer
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.png")):
        sys.exit(f"{out} already has photos in it: choose another folder, or empty it")
    src, f = _open(a.device)
    shooter = Photographer(a.count)
    h, w = f.image.shape[:2]
    view = (960, round(960 * h / w))
    pygame.init()
    screen, font = pygame.display.set_mode((view[0], view[1] + 40)), pygame.font.SysFont("dejavusans,arial", 20)
    pygame.display.set_caption("Calibration photos")
    print("Hold the board in view, keep it still for a moment, then move or tilt it. Cover the corners of the picture too.")
    try:
        while not shooter.done:
            if any(e.type == pygame.QUIT or e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE for e in pygame.event.get()):
                break
            new = src.latest(after=f.seq, timeout=0.5)
            if new is None:
                continue
            f, before = new, len(shooter.taken)
            said = shooter.offer(f.image)
            if len(shooter.taken) > before:
                cv2.imwrite(str(out / f"{len(shooter.taken):02d}.png"), shooter.taken[-1])
                print("  " + said, flush=True)
            img = f.image.copy()
            for v in shooter._views:
                cv2.polylines(img, [np.round(v).astype(np.int32)], True, (90, 170, 90), 2)
            if shooter.corners is not None:
                for p in shooter.corners.reshape(-1, 2):
                    cv2.circle(img, tuple(int(q) for q in p), 5, (40, 120, 230), -1)
            img = cv2.cvtColor(cv2.resize(img, view, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            screen.fill((245, 246, 248))
            screen.blit(pygame.image.frombuffer(img.tobytes(), view, "RGB"), (0, 0))
            screen.blit(font.render(f"{len(shooter.taken)}/{a.count}   {said}", True, (31, 35, 40)), (12, view[1] + 8))
            pygame.display.flip()
    finally:
        src.stop()
        pygame.quit()
    print(f"{out}: {len(shooter.taken)} photos of {w}×{h}. Next: python scripts/calibrate.py camera --images {out}")


def cmd_check(a):
    """Say in plain words whether the rig is ready."""
    import time
    from perception.pipeline import Perception
    spec = TableSpec.load(a.table) if a.table else TableSpec()
    src, f = _open(a.device)
    frames, end = [f], time.monotonic() + a.seconds
    try:
        while time.monotonic() < end:
            new = src.latest(after=frames[-1].seq, timeout=0.5)
            if new is not None:
                frames.append(new)
    finally:
        src.stop()
    problems = []

    def line(good, text, advice=""):
        print(("  ok    " if good else "  FIX   ") + text + ("" if good or not advice else f"\n        {advice}"))
        if not good:
            problems.append(text)
    h, w = f.image.shape[:2]
    fps = (len(frames) - 1) / max(frames[-1].t - frames[0].t, 1e-6)
    line(w > h, f"picture is {w}×{h}", "turn the phone sideways, or lock the app to landscape")
    line(fps >= 10, f"{fps:.0f} pictures per second", "move closer to the router, or choose a lower quality in the app")
    if fps >= 10 and w > 1280:
        print("        (1280×720 is enough, and faster)")
    cam = CameraModel.load(a.camera) if a.camera else None
    same = cam is None or tuple(cam.size) == (w, h)
    if cam is not None:
        line(same, f"calibration is for {cam.size[0]}×{cam.size[1]}", "stream at that size, or calibrate again at this one")
    light = [float(np.median(x.image)) for x in frames]
    swing = (max(light) - min(light)) / max(np.median(light), 1)
    line(swing < 0.06, f"brightness varies by {100 * swing:.0f} %", "lock exposure and white balance in the app; avoid flickering lamps")
    per = Perception(spec, cam or CameraModel.typical_webcam((w, h)))
    last = [per.markers(x.image)[0] for x in frames[-10:]]
    names = dict(zip(spec.corner_ids, ("top left", "top right", "bottom right", "bottom left")))
    missing = [f"{m} ({names[m]})" for m in spec.corner_ids if sum(m in s for s in last) < 0.8 * len(last)]
    line(not missing, "all four corner markers seen" if not missing else "corner markers not (always) seen: " + ", ".join(missing),
         "check that they are flat, in full view, evenly lit and not glaring")
    if cam is not None and same and not missing:
        res = per.tracker.update(last[-1])
        line(res.healthy, f"markers fit the table to {res.rms_px:.1f} px" if res.healthy else "the markers don't fit the table",
             "check their order, that all are the same way up, and the distances on the printed sheet")
        if res.healthy:
            c = per.tracker.pose.centre
            tilt = np.degrees(np.arccos(min(1.0, abs(float(per.tracker.pose.R[2, 2])))))
            print(f"        camera is {-c[2] / 10:.0f} cm above the table, tilted {tilt:.0f}°")
    print("Ready." if not problems else f"{len(problems)} thing{'s' * (len(problems) > 1)} to fix.")
    if a.save:
        cv2.imwrite(a.save, frames[-1].image)
    return 0 if not problems else 1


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
    p = sub.add_parser("sheets"); p.add_argument("--out", default="sheets.pdf"); p.add_argument("--table")
    p.add_argument("--robots", type=int, default=0, help="also print this many robot markers"); p.set_defaults(fn=cmd_sheets)
    p = sub.add_parser("photos"); p.add_argument("--device", required=True); p.add_argument("--out", default="photos")
    p.add_argument("--count", type=int, default=20); p.set_defaults(fn=cmd_photos)
    p = sub.add_parser("check"); p.add_argument("--device", required=True); p.add_argument("--camera"); p.add_argument("--table")
    p.add_argument("--seconds", type=float, default=4.0); p.add_argument("--save", help="also save one picture here")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("camera"); p.add_argument("--images", required=True); p.add_argument("--out", default="camera.json")
    p.set_defaults(fn=cmd_camera)
    p = sub.add_parser("table"); p.add_argument("--out", default="table.json"); p.set_defaults(fn=cmd_table)
    p = sub.add_parser("reference"); p.add_argument("clip"); p.add_argument("--camera", required=True)
    p.add_argument("--table"); p.add_argument("--frames", type=int, default=10); p.add_argument("--out", default="reference.png")
    p.set_defaults(fn=cmd_reference)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
