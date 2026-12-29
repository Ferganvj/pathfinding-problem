#!/usr/bin/env python3
"""Put virtual robots into the video of a recorded walk.

    python scripts/augment.py recordings/NAME                  # writes recordings/NAME-robots.mp4
    python scripts/augment.py recordings/NAME --outdoors       # for a street: slopes and kerbs
    python scripts/augment.py recordings/NAME --hide map,inset # only the robots and their routes
    python scripts/augment.py --rendered street --out demo.mp4 # no phone: a rendered walk

The robots drive on the map made from the same recording, up to that moment. Needs ffmpeg.
"""
import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np                                                  # noqa: E402

from mapping.app import RoomApp, RoomSettings                       # noqa: E402
from mapping.mapper import MapperParams, RoomMapper, around, outdoors   # noqa: E402
from mapping.overlay import LAYERS, Overlay                         # noqa: E402
from mapping.room import STREET_WALK, Drift, RoomWalk, flat, street     # noqa: E402
from mapping.walk import StrayWalk                                  # noqa: E402

MAP_FPS = 10.0
_walk = None


def _rendered(name: str, fps: float) -> RoomWalk:
    if name == "street":
        return RoomWalk(street(), path=STREET_WALK, fps=fps, drift=Drift(hill=0.04), seed=2)
    return RoomWalk(flat(), fps=fps, seed=2)


def _open(name, fps):
    global _walk
    _walk = _rendered(name, fps)


def _frame(job):
    i, width = job
    f = _walk.frame(i)
    f.picture = _walk.view(i, width)
    return f


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", nargs="?", help="a Stray Scanner folder, with its rgb.mp4")
    ap.add_argument("--rendered", choices=("flat", "street"), help="use a rendered walk instead")
    ap.add_argument("--out", help="the video to write (default: next to the recording)")
    ap.add_argument("--outdoors", action="store_true", help="the ground may slope, and a kerb is a drop")
    ap.add_argument("--robots", type=int, default=4)
    ap.add_argument("--hide", default="", help=f"layers to leave out, with commas: {', '.join(LAYERS)}")
    ap.add_argument("--size", type=int, default=1280, help="long side of the video, pixels")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the walk where the video starts")
    ap.add_argument("--seconds", type=float, help="length of the video")
    ap.add_argument("--seed", type=int, default=1, help="another number gives other robots and goals")
    args = ap.parse_args()
    if bool(args.recording) == bool(args.rendered):
        ap.error("give a recording folder, or --rendered")
    hide = {x.strip() for x in args.hide.split(",") if x.strip()}
    if hide - set(LAYERS):
        ap.error(f"--hide knows {', '.join(LAYERS)}")
    if not 1 <= args.robots <= 8:
        ap.error("--robots must be 1 to 8")
    if shutil.which("ffmpeg") is None:
        print("This needs ffmpeg, for example: sudo apt install ffmpeg")
        return 1

    pool = None
    if args.rendered:
        fps = min(args.fps, 20.0)
        walk = _rendered(args.rendered, fps)
        positions = np.array([walk.told_pose(i)[1] for i in range(len(walk))])
        last = len(walk) if args.seconds is None else min(len(walk), int((args.start + args.seconds) * fps) + 1)
        pool = ProcessPoolExecutor(min(6, max(1, (os.cpu_count() or 2) // 2)), initializer=_open,
                                   initargs=(args.rendered, fps))
        frames, total = pool.map(_frame, [(i, args.size) for i in range(last)], chunksize=4), last
        name = f"{args.rendered}-robots.mp4"
    else:
        try:
            walk = StrayWalk(args.recording)
            if not (walk.folder / "rgb.mp4").exists():
                raise FileNotFoundError(f"{walk.folder} has no rgb.mp4, so there is no video to draw on")
        except (FileNotFoundError, ValueError) as e:
            print(e)
            return 1
        times = np.array([float(r["timestamp"]) for r in walk.rows])
        rate = (len(times) - 1) / max(1e-6, times[-1] - times[0])
        walk.every = max(1, round(rate / args.fps))
        fps = rate / walk.every
        positions = np.array([[float(r[k]) for k in ("x", "y", "z")] for r in walk.rows])
        frames, total = walk.frames(video=True), len(walk)
        name = walk.folder.resolve().name + "-robots.mp4"
    out = pathlib.Path(args.out) if args.out else \
        (pathlib.Path(args.recording).resolve().parent / name if args.recording else pathlib.Path(name))

    app = RoomApp(RoomMapper(outdoors() if args.outdoors or args.rendered == "street" else MapperParams(),
                             around(positions)),
                  RoomSettings(robots=args.robots, goals="ahead", speeds=(2, 3), rest_s=0.2, seed=args.seed))
    overlay = Overlay(app, args.size, set(LAYERS) - hide)
    map_every = max(1, round(fps / MAP_FPS))
    video, first, n, t0 = None, None, 0, time.monotonic()
    try:
        for i, f in enumerate(frames):
            first = f.t if first is None else first
            if i % map_every == 0:
                app.step(f)
            if args.seconds is not None and f.t - first > args.start + args.seconds:
                break
            if f.picture is None or f.t - first < args.start:
                continue
            img = overlay.draw(f)
            if video is None:
                h, w = img.shape[:2]
                video = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                          "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-crf", "20",
                                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                                         stdin=subprocess.PIPE)
            video.stdin.write(img.tobytes())
            n += 1
            if n % 100 == 0:
                print(f"  {i + 1} of {total} pictures, {time.monotonic() - t0:.0f} s", flush=True)
    except BrokenPipeError:                                 # ffmpeg gave up, and has said why
        pass
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        if video is not None:
            try:
                video.stdin.close()
            except BrokenPipeError:
                pass
            video.wait()
    if video is None or video.returncode:
        print("No video was written: no picture could be read from the recording." if video is None else "ffmpeg failed.")
        return 1
    if app.engine is None:
        print("No robots: not enough free floor was found. Point the phone more at the ground ahead.")
    print(f"{out}: {n / fps:.0f} s. Robots reached {app.arrivals} goals.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
