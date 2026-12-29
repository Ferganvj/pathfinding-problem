#!/usr/bin/env python3
"""Record docs/v3-mapping.gif: a walk through the rendered flat, with robots following. Needs ffmpeg."""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pygame                                                       # noqa: E402

from mapping.app import RoomApp, RoomSettings                       # noqa: E402
from mapping.draw import RoomRenderer                               # noqa: E402
from mapping.room import RoomWalk, flat                             # noqa: E402

EVERY, FPS = 2, 12                                                  # every second picture, shown 2.4 × faster


def main() -> None:
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "v3-mapping.gif"
    app = RoomApp(settings=RoomSettings(seed=2))
    walk = RoomWalk(flat(), colour=True, seed=2)
    view = None
    tmp = pathlib.Path(tempfile.mkdtemp())
    n = 0
    for i, f in enumerate(walk.frames()):
        app.step(f)
        if view is None:                                            # the whole flat, so the view stays still
            (x0, y0), (x1, y1) = app.mapper.cell_of(-0.5, -0.5), app.mapper.cell_of(8.5, 6.5)
            view = RoomRenderer(app, "Mapping a rendered flat while walking", extent=(x0, y0, x1 + 1, y1 + 1))
        if i % EVERY == 0:
            pygame.image.save(view.frame(), str(tmp / f"f{n:05d}.png"))
            n += 1
    for _ in range(FPS):
        shutil.copy(tmp / f"f{n - 1:05d}.png", tmp / f"f{n:05d}.png")
        n += 1
    vf = "scale=900:-1:flags=lanczos"
    src = ["-framerate", str(FPS), "-i", str(tmp / "f%05d.png")]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *src, "-vf", f"{vf},palettegen=max_colors=64:stats_mode=diff",
                    str(tmp / "pal.png")], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *src, "-i", str(tmp / "pal.png"), "-lavfi",
                    f"{vf} [x]; [x][1:v] paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", str(out)], check=True)
    shutil.copy(tmp / f"f{n // 2:05d}.png", out.with_suffix(".still.png")) if "--still" in sys.argv else None
    shutil.rmtree(tmp)
    print(f"{n} frames -> {out} ({out.stat().st_size // 1024} KB); goals reached {app.arrivals}")


if __name__ == "__main__":
    main()
