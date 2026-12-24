"""Simulated robots driven through the real controller, with things going wrong on the way.

    python scripts/robots_demo.py                        # text only, a few seconds
    python scripts/robots_demo.py --video out.mp4        # with rendered camera frames (slow; needs ffmpeg)

Six robots with uneven speeds, over a radio that loses 15 % of all messages. On the way:
a box lands in front of a robot, the camera goes dark, the controller crashes and is
restarted, and one robot can't be reached for a while.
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
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learn import one_thread  # noqa: E402

one_thread()

from robots.links import Radio  # noqa: E402
from robots.sim import Sim  # noqa: E402

STARTS = {"R1": (0, 1), "R2": (0, 4), "R3": (0, 7), "R4": (11, 0), "R5": (11, 3), "R6": (11, 6)}
GOALS = {"R1": (10, 1), "R2": (10, 5), "R3": (9, 7), "R4": (1, 0), "R5": (1, 3), "R6": (1, 6)}


class Script:
    """What goes wrong, and when."""

    def __init__(self, sim: Sim):
        self.sim, self.event, self.log = sim, "Six robots, 15 % of radio messages lost", []
        self.plan = [(2.0, "A box lands on the table", self.box), (4.0, "The camera goes dark: everyone holds", self.dark),
                     (5.0, "The camera is back", self.light), (6.5, "The controller crashes: robots stop themselves", self.crash),
                     (7.5, "A new controller takes over", self.back), (9.0, "R5 can't be reached: it stops, others go on", self.cut),
                     (12.0, "R5 is back", self.uncut)]

    def box(self):
        taken = {c for cells in self.sim.engine.occupied().values() for c in cells}
        self.sim.walls.add(next(c for c in ((5, 3), (6, 3), (5, 4), (6, 5)) if c not in taken))

    def dark(self): self.sim.camera_on = False
    def light(self): self.sim.camera_on = True
    def crash(self): self.sim.controller_on = False
    def cut(self): self.sim.radio.cut.add("R5")
    def uncut(self): self.sim.radio.cut.clear()

    def back(self):
        self.sim.new_controller()
        self.sim.controller_on = True

    def __call__(self):
        while self.plan and self.sim.now >= self.plan[0][0]:
            _, self.event, act = self.plan.pop(0)
            act()
            print(f"  {self.sim.now:5.1f} s  {self.event}", flush=True)
        for text in self.sim.said[len(self.log):]:
            print(f"  {self.sim.now:5.1f} s    · {text}", flush=True)
            self.log.append(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="write an MP4 (or GIF) of the live view")
    args = ap.parse_args(argv)
    sim = Sim(STARTS, GOALS, radio=Radio(loss=0.15, seed=4), seed=2, camera="rendered" if args.video else "direct",
              fps=10 if args.video else 20, camera_delay_s=0.05,
              camera_noise=0.0 if args.video else 2.0)        # noise makes the file several times larger
    script = Script(sim)
    if args.video:
        film(sim, script, Path(args.video))
    else:
        sim.run(120, until=lambda: sim.arrived and not script.plan, each=script)
    print(f"{'All arrived' if sim.arrived else 'NOT all arrived'} after {sim.now:.1f} s; "
          f"robot bodies never closer than {sim.closest:.0f} mm")


def film(sim: Sim, script: Script, out: Path) -> None:
    import pygame

    from live.draw import H, W, LiveView
    pygame.init()
    names = sorted(sim.robots)
    view = LiveView(sim_spec(), sim_cam(), sorted(sim.robots))
    screen = pygame.Surface((W, H))
    tmp, n, last = Path(tempfile.mkdtemp()), 0, 0.0
    done_at = None
    while sim.now < 60 and (done_at is None or sim.now < done_at + 1.5):
        sim.run(0.1, each=script)
        if sim.arrived and not script.plan and done_at is None:
            done_at = sim.now
        snap = sim.fleet.snapshot
        view.draw(screen, getattr(sim, "image", None) if sim.camera_on else None, snap, sim.engine,
                  sim.perception.tracker.pose if hasattr(sim, "perception") else None, title="Simulated robots",
                  status=script.event, caption="Rendered camera, real perception, real controller, simulated robots and radio",
                  log=[" · ".join(f"{r}: {'controller down' if not sim.controller_on else sim.fleet.status(r, sim.now)}"
                                  for r in names[i:i + 2]) for i in range(0, len(names), 2)])
        pygame.image.save(screen, str(tmp / f"f{n:05d}.png"))
        n += 1
    if out.suffix == ".gif":
        vf = "fps=5,crop=iw:ih*608/640:0:0,scale=860:-1:flags=lanczos"
        pal = tmp / "pal.png"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "10", "-i", str(tmp / "f%05d.png"), "-vf",
                        f"{vf},palettegen=max_colors=160:stats_mode=full", str(pal)], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "10", "-i", str(tmp / "f%05d.png"), "-i", str(pal),
                        "-lavfi", f"{vf} [x]; [x][1:v] paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", str(out)],
                       check=True)
    else:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "10", "-i", str(tmp / "f%05d.png"), "-c:v",
                        "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(out)], check=True)
    shutil.rmtree(tmp)
    print(f"{n} frames -> {out} ({out.stat().st_size // 1024} KB)")


def sim_spec():
    from perception.synth import default_rig
    return default_rig()[0]


def sim_cam():
    from perception.synth import default_rig
    return default_rig()[1]


if __name__ == "__main__":
    main()
