"""Record the README GIF: the simulator driven by a short script of mouse actions.

    python scripts/record_sim.py docs/v3-sim.gif

Runs headless with the planner in this process, node-limited, so the run is the
same every time (the latencies shown are real, measured on this machine). Frames
are drawn at double size and smoothed. Needs ffmpeg on the PATH.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pygame  # noqa: E402

from sim.app import Settings, SimApp  # noqa: E402
from sim.draw import Renderer  # noqa: E402

FPS = 15          # GIF frame rate; the simulation runs at real speed (0.1 s per tick)
SEED = 6


def main() -> None:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "v3-sim.gif")
    pygame.init()
    pygame.display.set_mode((1, 1))
    app = SimApp(Settings(seed=SEED, robots=8, speeds=(3, 5)))
    r = Renderer(app, scale=2)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="v3sim-"))
    n = [0]

    def shot(cursor=None, times=1):
        img = r.frame(cursor=cursor)
        for _ in range(times):
            pygame.image.save(img, str(tmp / f"f{n[0]:05d}.png"))
            n[0] += 1

    def run(seconds, cursor=None):
        for _ in range(int(seconds * FPS)):
            app.update(1 / FPS)
            shot(cursor)

    def drag(cells, button=1, frames_per_cell=2):
        app.press(cells[0], button)
        app.hover = cells[0]
        shot(cells[0], frames_per_cell)
        for c in cells[1:]:
            app.motion(c)
            app.update(1 / FPS)
            shot(c, frames_per_cell)
        app.release(cells[-1])
        app.hover = None

    shot(times=FPS)                                     # 1 s on the start
    run(0.8)
    # 1. A person starts walking across the middle of the floor.
    app.toggle_person()
    run(1.6)
    # 2. A wall across several routes.
    wall = [(11, y) for y in range(2, 11)]
    drag(wall)
    run(3.0, cursor=wall[-1])
    # 3. Erase part of it: robots switch to a shorter way if it saves enough.
    drag([(11, 6), (11, 7)], button=3, frames_per_cell=3)
    run(2.2, cursor=(11, 7))
    # 4. Move a goal.
    goal = app.engine.goals["A3"]
    target = (3, 11) if goal != (3, 11) else (4, 11)
    path = [goal] + [(round(goal[0] + (target[0] - goal[0]) * i / 6), round(goal[1] + (target[1] - goal[1]) * i / 6))
                     for i in range(1, 7)]
    drag(path, frames_per_cell=1)
    run(2.0, cursor=target)
    for _ in range(40 * FPS):                           # until everyone arrives
        if app.engine.arrived:
            break
        app.update(1 / FPS)
        shot()
    shot(times=int(1.5 * FPS))

    pal = tmp / "pal.png"
    vf = "scale=960:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "f%05d.png"),
                    "-vf", f"{vf},palettegen=max_colors=64:stats_mode=diff", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "f%05d.png"),
                    "-i", str(pal), "-lavfi", f"{vf} [x]; [x][1:v] paletteuse=dither=none:diff_mode=rectangle",
                    "-loop", "0", str(out)], check=True)
    shutil.rmtree(tmp)
    print(f"{n[0]} frames -> {out} ({out.stat().st_size // 1024} KB), plans: {app.engine.plan_version}")


if __name__ == "__main__":
    main()
