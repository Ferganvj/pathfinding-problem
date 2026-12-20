"""Minimal debug viewer: replay a recorded engine run in a pygame window.

    python scripts/view_record.py run.json            # window; space = pause, right arrow = step, esc = quit
    python scripts/view_record.py run.json --png out/ # headless: one PNG per tick

The run is rebuilt from its record with the recorded planner results, so it
replays exactly, even if it was planned against a wall-clock budget. This is a
debugging aid for M2a, not the M3 simulator.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from engine import Engine  # noqa: E402

CELL = 36
COLOURS = ["#2563b8", "#d0611a", "#0a9384", "#b07f0a", "#8645b8", "#3f8f22", "#c23b33", "#5a4fcf"]
INK, GRID_LINE, WALL, PAPER = "#1f2328", "#d8dce0", "#4b5258", "#ffffff"


def draw(screen, font, eng, ids):
    import pygame as pg
    screen.fill(PAPER)
    for x in range(eng.cols):
        for y in range(eng.rows):
            r = pg.Rect(x * CELL, y * CELL, CELL, CELL)
            pg.draw.rect(screen, WALL if (x, y) in eng.blocked else PAPER, r)
            pg.draw.rect(screen, GRID_LINE, r, 1)
    centre = lambda c: (c[0] * CELL + CELL // 2, c[1] * CELL + CELL // 2)
    goals = eng.effective_goals()
    for i, rid in enumerate(ids):
        col = COLOURS[i % len(COLOURS)]
        g = goals[rid]
        pg.draw.rect(screen, col, pg.Rect(g[0] * CELL + 9, g[1] * CELL + 9, CELL - 18, CELL - 18), 2)
        if eng.paths and len(eng.paths[rid]) > 1:
            pg.draw.lines(screen, col, False, [centre(c) for c in eng.paths[rid]], 2)
    held = set(eng.history[-1].held) if eng.history else set()
    for i, rid in enumerate(ids):
        c = centre(eng.pos[rid])
        pg.draw.circle(screen, COLOURS[i % len(COLOURS)], c, CELL // 2 - 5)
        if rid in held:
            pg.draw.circle(screen, INK, c, CELL // 2 - 2, 2)
        label = font.render(rid, True, PAPER)
        screen.blit(label, label.get_rect(center=c))
    rep = eng.history[-1] if eng.history else None
    text = f"tick {eng.tick_no}" + (f"  {rep.status}  plan v{rep.plan_version} ({rep.planner or '-'})  {rep.message}" if rep else "")
    screen.blit(font.render(text, True, INK), (6, eng.rows * CELL + 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("--ticks", type=int, default=None, help="how many ticks to replay (default: until all arrive, max 300)")
    ap.add_argument("--png", default=None, help="write one PNG per tick to this folder instead of opening a window")
    args = ap.parse_args()
    if args.png:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame as pg

    rec = pathlib.Path(args.record).read_text()
    n_events = max([e["tick"] for e in json.loads(rec)["events"]], default=0) + 1
    limit = args.ticks or 300
    pg.init()
    font = pg.font.SysFont(None, 18)
    probe = Engine.replay(rec, ticks=0, use_recorded_plans=True)
    ids = sorted(probe.pos)
    screen = pg.display.set_mode((probe.cols * CELL, probe.rows * CELL + 28))
    clock = pg.time.Clock()
    t, paused = 0, False
    while t <= limit:
        eng = Engine.replay(rec, ticks=t, use_recorded_plans=True)
        draw(screen, font, eng, ids)
        if args.png:
            pathlib.Path(args.png).mkdir(parents=True, exist_ok=True)
            pg.image.save(screen, str(pathlib.Path(args.png) / f"tick_{t:04d}.png"))
        else:
            pg.display.flip()
            step = False
            while not step:
                for e in pg.event.get():
                    if e.type == pg.QUIT or e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE:
                        return
                    if e.type == pg.KEYDOWN and e.key == pg.K_SPACE:
                        paused = not paused
                    if e.type == pg.KEYDOWN and e.key == pg.K_RIGHT:
                        step = True
                if not paused:
                    step = True
                clock.tick(4)
        if args.ticks is None and t >= n_events and eng.arrived:
            break
        t += 1
    pg.quit()


if __name__ == "__main__":
    main()
