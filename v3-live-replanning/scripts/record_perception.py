"""Record docs/v3-perception.gif: the rendered tabletop session, as the camera sees it
and as the engine sees it, with three virtual robots replanning around what the
camera reports.

    python scripts/record_perception.py [out.gif]

Left: the camera frame with the grid projected onto the table: BLOCKED cells dark,
UNKNOWN cells amber, detected robot markers ringed. Right: the engine's map and
the virtual robots' routes. The frames are rendered (perception/synth.py), not
filmed, and without sensor noise so the GIF stays small (the tests add noise).
Needs ffmpeg on the PATH.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from engine import deterministic_planner  # noqa: E402
from engine.live import LiveEngine  # noqa: E402
from perception.pipeline import Perception  # noqa: E402
from perception.rig import project  # noqa: E402
from perception.scenario import FPS, REFERENCE_FRAMES, table_session  # noqa: E402
from perception.synth import Renderer, default_rig  # noqa: E402
from sim.draw import BORDER, GRIDC, INK, LINE, PAGE, PANEL, ROBOT_COLOURS, SUB, WALL, WALL_EDGE  # noqa: E402
from world import BLOCKED, UNKNOWN  # noqa: E402
from world.loop import run_loop  # noqa: E402
from world.sync import MapSync  # noqa: E402

K = 2                                   # draw at double size, then smooth down
W, H = 1280, 600
CAM_W, CAM_H = 800, 450
TOP = 58
BLOCK_FILL, UNKNOWN_FILL, UNKNOWN_EDGE = (55, 65, 81), (214, 170, 92), (166, 124, 50)
UNKNOWN_SOFT = (247, 236, 214)
REAL_ROBOT = (75, 85, 99)
ROBOTS = {"A1": ((0, 4), (11, 4)), "A2": ((5, 0), (5, 7)), "A3": ((11, 7), (0, 6))}
SPEEDS = {"A1": 5, "A2": 6, "A3": 5}      # engine ticks (10 Hz) per cell: slow enough to meet the boxes


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def main():
    import argparse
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
    font = lambda size, bold=False: pygame.font.SysFont("DejaVu Sans", size * K, bold=bold)
    f_title, f_chip, f_small, f_label = font(18, True), font(13), font(12), font(11, True)
    screen = pygame.Surface((W * K, H * K))
    colours = {r: hexrgb(ROBOT_COLOURS[i]) for i, r in enumerate(ROBOTS)}

    # cell outlines on the camera image (table plane), scaled to the left panel
    sx = CAM_W / cam.size[0]
    corners = {}
    for y in range(spec.rows):
        for x in range(spec.cols):
            c = spec.cell_mm
            pts = [[x * c, y * c, 0], [(x + 1) * c, y * c, 0], [(x + 1) * c, (y + 1) * c, 0], [x * c, (y + 1) * c, 0]]
            corners[(x, y)] = [(px * sx * K + 24 * K, py * sx * K + TOP * K) for px, py in project(cam, pose, pts)]

    gx0, gy0 = (24 + CAM_W + 28) * K, (TOP + 40) * K
    cell = int((W - 24 - CAM_W - 28 - 24) / spec.cols) * K

    def gc(c):
        return gx0 + c[0] * cell + cell // 2, gy0 + c[1] * cell + cell // 2

    def text(msg, f, col, xy, anchor="topleft"):
        img = f.render(msg, True, col)
        r = img.get_rect(**{anchor: xy})
        screen.blit(img, r)
        return r

    tmp = Path(tempfile.mkdtemp())
    n = 0
    last_event, hold = "", 0
    stream = frames[REFERENCE_FRAMES:]
    stream += [(stream[-1][0] + (i + 1) / FPS, frames[-1][1]) for i in range(int(FPS * 12))]
    for i, step in enumerate(run_loop(stream, per, eng, sync)):
        f = min(i + REFERENCE_FRAMES, len(truth) - 1)
        if i + REFERENCE_FRAMES < len(truth) and truth[f].events:
            last_event = truth[f].events[0]
        if i % 2:
            continue                                    # 15 fps
        if i + REFERENCE_FRAMES >= len(truth) and eng.arrived:
            hold += 1
            if hold > 15:
                break                                   # one second on the end
        snap = step.snapshot
        screen.fill(PAGE)
        text("Camera → map → replan", f_title, INK, (24 * K, 18 * K))
        status = "Table pose OK" if snap.healthy else "Table pose lost: all robots stop"
        text(status, f_chip, INK if snap.healthy else (150, 60, 40), (330 * K, 21 * K))
        ms = f"{snap.timings['total'] * 1000:.0f} ms" if "total" in snap.timings else "–"
        text(f"Perception {ms} · plan v{eng.plan_version}", f_chip, SUB,
             (620 * K, 21 * K))
        if last_event:
            text(last_event, f_chip, SUB, ((W - 24) * K, 21 * K), "topright")
        # camera view
        img = cv2.resize(step.frame, (CAM_W * K, CAM_H * K), interpolation=cv2.INTER_AREA)
        surf = pygame.image.frombuffer(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes(), (CAM_W * K, CAM_H * K), "RGB")
        screen.blit(surf, (24 * K, TOP * K))
        over = pygame.Surface((W * K, H * K), pygame.SRCALPHA)
        for y in range(spec.rows):
            for x in range(spec.cols):
                st = snap.states[y, x]
                if st == BLOCKED:
                    pygame.draw.polygon(over, BLOCK_FILL + (120,), corners[(x, y)])
                elif st == UNKNOWN:
                    pygame.draw.polygon(over, UNKNOWN_FILL + (105,), corners[(x, y)])
                pygame.draw.polygon(over, (255, 255, 255, 70), corners[(x, y)], K)
        screen.blit(over, (0, 0))
        for mid, r in snap.robots.items():
            px = project(cam, per.tracker.pose, [[r.xy_mm[0], r.xy_mm[1], -spec.robot_height_mm]])[0]
            c = (int(px[0] * sx * K + 24 * K), int(px[1] * sx * K + TOP * K))
            pygame.draw.circle(screen, (255, 255, 255), c, 17 * K, 3 * K)
            text(f"robot {mid}", f_label, (255, 255, 255), (c[0], c[1] - 20 * K), "midbottom")
        pygame.draw.rect(screen, BORDER, (24 * K, TOP * K, CAM_W * K, CAM_H * K), K)
        text("Camera (rendered test scene)", f_small, SUB, (24 * K, (TOP + CAM_H + 8) * K))
        # engine view
        text("What the engine plans on", f_chip, INK, (gx0, (TOP + 6) * K))
        gw, gh = cell * spec.cols, cell * spec.rows
        pygame.draw.rect(screen, PANEL, (gx0, gy0, gw, gh))
        for y in range(spec.rows):
            for x in range(spec.cols):
                rect = (gx0 + x * cell, gy0 + y * cell, cell, cell)
                if (x, y) in eng.walls:
                    pygame.draw.rect(screen, WALL, rect)
                    for k in range(-cell, cell, 6 * K):
                        pygame.draw.line(screen, (188, 194, 201), (rect[0] + max(k, 0), rect[1] + max(-k, 0)),
                                         (rect[0] + min(k + cell, cell), rect[1] + min(cell - k, cell)), K)
                    pygame.draw.rect(screen, WALL_EDGE, rect, K)
                elif (x, y) in eng.dynamic:
                    pygame.draw.rect(screen, UNKNOWN_SOFT, rect)
                    pygame.draw.rect(screen, UNKNOWN_EDGE, rect, K)
                else:
                    pygame.draw.rect(screen, GRIDC, rect, K)
        for mid, r in snap.robots.items():
            pygame.draw.circle(screen, REAL_ROBOT, gc(r.cell), int(cell * 0.32))
            text(str(mid), f_label, (255, 255, 255), gc(r.cell), "center")
        for rid, (s, g) in ROBOTS.items():
            col = colours[rid]
            pygame.draw.circle(screen, col, gc(eng.goals[rid]), int(cell * 0.30), 2 * K)
            path = [eng.pos[rid]]
            for c in (eng.plan_paths[rid][eng.progress[rid]:] if eng.plan_paths is not None else []):
                if c != path[-1]:
                    path.append(c)
            if len(path) > 1:
                pygame.draw.lines(screen, col, False, [gc(c) for c in path], 3 * K)
        for rid in ROBOTS:
            col = colours[rid]
            pos = eng.pos[rid]
            if rid in eng.moving:
                _, left, tgt = eng.moving[rid]
                spd = eng.speeds[rid]
                u = 1 - left / spd
                a, b = gc(pos), gc(tgt)
                c = (int(a[0] + (b[0] - a[0]) * u), int(a[1] + (b[1] - a[1]) * u))
            else:
                c = gc(pos)
            pygame.draw.circle(screen, col, c, int(cell * 0.34))
            if eng.stall.get(rid, 0) > 0:
                pygame.draw.circle(screen, INK, c, int(cell * 0.44), 2 * K)
            text(rid, f_label, (255, 255, 255), c, "center")
        pygame.draw.rect(screen, BORDER, (gx0, gy0, gw, gh), K)
        # legend
        ly = gy0 + gh + 22 * K
        items = [("Blocked", "wall"), ("Unknown: robots keep out", "unknown"), ("Real robot (camera)", "real"),
                 ("Virtual robot · goal ring", "virtual"), ("Stopped", "stopped")]
        for j, (label, kind) in enumerate(items):
            y = ly + j * 24 * K
            box = (gx0, y, 16 * K, 16 * K)
            if kind == "wall":
                pygame.draw.rect(screen, WALL, box); pygame.draw.rect(screen, WALL_EDGE, box, K)
            elif kind == "unknown":
                pygame.draw.rect(screen, UNKNOWN_SOFT, box); pygame.draw.rect(screen, UNKNOWN_EDGE, box, K)
            elif kind == "real":
                pygame.draw.circle(screen, REAL_ROBOT, (gx0 + 8 * K, y + 8 * K), 8 * K)
            elif kind == "virtual":
                pygame.draw.circle(screen, colours["A1"], (gx0 + 8 * K, y + 8 * K), 8 * K)
            else:
                pygame.draw.circle(screen, colours["A2"], (gx0 + 8 * K, y + 8 * K), 6 * K)
                pygame.draw.circle(screen, INK, (gx0 + 8 * K, y + 8 * K), 9 * K, K)
            text(label, f_small, SUB, (gx0 + 26 * K, y))
        small = pygame.transform.smoothscale(screen, (W, H))
        pygame.image.save(small, str(tmp / f"f{n:05d}.png"))
        n += 1
    pal = tmp / "pal.png"
    fps = FPS / 2
    vf = "scale=1100:-1:flags=lanczos"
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
