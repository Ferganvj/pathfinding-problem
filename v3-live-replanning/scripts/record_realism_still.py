"""Render docs/v3-realism.png: one frame of the scripted session under a drifting
light, seen by the M4 pipeline and by the pipeline with the four options on.

    python scripts/record_realism_still.py [out.png] [--frame 87]

Both pipelines watch the same rendered frames from the start, so each has had
the same time to settle. Frame 87 is where the drifting light makes the M4
pipeline block the most empty cells (52 of 96 here, against 2 with the options).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from types import SimpleNamespace  # noqa: E402

from live.draw import CAM_H, CAM_W, CAM_X, H, TOP, W, LiveView  # noqa: E402
from perception.pipeline import DetectParams, Perception  # noqa: E402
from perception.scenario import REFERENCE_FRAMES, table_session  # noqa: E402
from perception.synth import Realism, Renderer, default_rig  # noqa: E402
from world import BLOCKED  # noqa: E402

K = 2                                    # draw at double size, then smooth down
PIPELINES = (
    ("M4 pipeline", DetectParams()),
    ("With the four options", DetectParams(lighting="local", robot_shadows=True, edges=True, marker_retry=True)),
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default=str(Path(__file__).resolve().parent.parent / "docs" / "v3-realism.png"))
    ap.add_argument("--frame", type=int, default=87)
    args = ap.parse_args()
    spec, cam, pose = default_rig()
    truth = table_session("cardboard")
    rend = Renderer(spec, cam, pose, seed=3, noise=0, realism=Realism(uneven=0.2, drift_s=6.0))
    frames = [rend.render(t.scene) for t in truth[:args.frame + 1]]

    occ = np.zeros((spec.rows, spec.cols), bool)
    for b in truth[args.frame].scene.boxes:
        x0, y0 = spec.cell_of(b.x0, b.y0)
        x1, y1 = spec.cell_of(b.x1 - 1e-6, b.y1 - 1e-6)
        occ[y0:y1 + 1, x0:x1 + 1] = True

    pygame.init()
    crop = pygame.Rect(0, 0, (CAM_X * 2 + CAM_W) * K, (TOP + CAM_H + 30) * K)
    panels = []
    for name, params in PIPELINES:
        per = Perception(spec, cam, params)
        per.capture_reference(frames[:REFERENCE_FRAMES])
        for f in range(REFERENCE_FRAMES, args.frame + 1):
            snap = per.process(frames[f], truth[f].t)
        false = int(((snap.states == BLOCKED) & ~occ).sum())
        empty = int((~occ).sum())
        view = LiveView(spec, cam, [], k=K)
        surf = pygame.Surface((W * K, H * K))
        no_robots = SimpleNamespace(walls=set(), dynamic=set(), goals={}, moving={}, plan_paths={}, pos={},
                                    progress={}, speeds={}, stall={}, tick_no=0)       # the map panel is cropped off
        view.draw(surf, frames[args.frame], snap, no_robots, per.tracker.pose, title=name,
                  status=f"{false} of {empty} empty cells blocked",
                  caption="Rendered camera, drifting light from one side")
        panels.append(surf.subsurface(crop).copy())
        print(f"{name}: {false} of {empty} empty cells blocked")

    gap = 8 * K
    sheet = pygame.Surface((crop.w * 2 + gap, crop.h))
    sheet.fill((214, 219, 224))
    sheet.blit(panels[0], (0, 0))
    sheet.blit(panels[1], (crop.w + gap, 0))
    out_w = 1400
    sheet = pygame.transform.smoothscale(sheet, (out_w, round(sheet.get_height() * out_w / sheet.get_width())))
    pygame.image.save(sheet, args.out)
    print(f"-> {args.out} ({Path(args.out).stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
