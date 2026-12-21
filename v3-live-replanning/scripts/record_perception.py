"""Record docs/v3-perception.gif: the rendered tabletop session, as the camera sees it
and as the engine sees it, with three virtual robots replanning around what the
camera reports.

    python scripts/record_perception.py [out.gif]

Drawn with the live window's view (live/draw.py). The frames are rendered
(perception/synth.py), not filmed, and without sensor noise so the GIF stays
small (the tests add noise). Needs ffmpeg on the PATH.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pygame  # noqa: E402

from engine import deterministic_planner  # noqa: E402
from engine.live import LiveEngine  # noqa: E402
from live.draw import H, W, LiveView  # noqa: E402
from perception.pipeline import Perception  # noqa: E402
from perception.scenario import FPS, REFERENCE_FRAMES, table_session  # noqa: E402
from perception.synth import Renderer, default_rig  # noqa: E402
from world.loop import run_loop  # noqa: E402
from world.sync import MapSync  # noqa: E402

K = 2                                   # draw at double size, then smooth down
ROBOTS = {"A1": ((0, 4), (11, 4)), "A2": ((5, 0), (5, 7)), "A3": ((11, 7), (0, 6))}
SPEEDS = {"A1": 5, "A2": 6, "A3": 5}      # engine ticks (10 Hz) per cell: slow enough to meet the boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default=str(Path(__file__).resolve().parent.parent / "docs" / "v3-perception.gif"))
    out = Path(ap.parse_args().out)
    spec, cam, pose = default_rig()
    truth = table_session()
    rend = Renderer(spec, cam, pose, seed=3, noise=0)
    frames = [(t.t, rend.render(t.scene)) for t in truth]
    per = Perception(spec, cam)
    per.capture_reference([f for _, f in frames[:REFERENCE_FRAMES]])
    eng = LiveEngine(spec.rows, spec.cols, set(), {r: s for r, (s, _) in ROBOTS.items()},
                     {r: g for r, (_, g) in ROBOTS.items()}, planner=deterministic_planner(2000), speeds=SPEEDS)
    sync = MapSync(eng)
    pygame.init()
    screen = pygame.Surface((W * K, H * K))
    view = LiveView(spec, cam, list(ROBOTS), k=K)

    tmp = Path(tempfile.mkdtemp())
    n = 0
    last_event, hold = "", 0
    stream = frames[REFERENCE_FRAMES:]
    stream += [(stream[-1][0] + (i + 1) / FPS, frames[-1][1]) for i in range(int(FPS * 12))]
    for i, step in enumerate(run_loop(stream, per, eng, sync)):
        f = i + REFERENCE_FRAMES
        if f < len(truth) and truth[f].events:
            last_event = truth[f].events[0]
        if i % 2:
            continue                                    # 15 fps
        if f >= len(truth) and eng.arrived:
            hold += 1
            if hold > 15:
                break                                   # one second on the end
        snap = step.snapshot
        status = "Table pose OK" if snap.healthy else "Table pose lost: all robots stop"
        ms = f"{snap.timings['total'] * 1000:.0f} ms" if "total" in snap.timings else "–"
        view.draw(screen, step.frame, snap, eng, per.tracker.pose, status=status,
                  info=f"Perception {ms} · plan v{eng.plan_version}", event=last_event,
                  caption="Camera (rendered test scene)")
        pygame.image.save(pygame.transform.smoothscale(screen, (W, H)), str(tmp / f"f{n:05d}.png"))
        n += 1
    pal = tmp / "pal.png"
    fps = FPS / 2
    vf = "crop=iw:ih*600/640:0:0,scale=1100:-1:flags=lanczos"     # the live window's help line isn't used here
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(tmp / "f%05d.png"),
                    "-vf", f"{vf},palettegen=max_colors=128:stats_mode=diff", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(tmp / "f%05d.png"),
                    "-i", str(pal), "-lavfi", f"{vf} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    "-loop", "0", str(out)], check=True)
    keep = os.environ.get("KEEP_FRAMES")
    if keep:
        shutil.copytree(tmp, keep, dirs_exist_ok=True)
    shutil.rmtree(tmp)
    print(f"{n} frames -> {out} ({out.stat().st_size // 1024} KB), plans: {eng.plan_version}, arrived: {eng.arrived}")


if __name__ == "__main__":
    main()
