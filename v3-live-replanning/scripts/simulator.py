"""Run the v3 simulator in a window.

    python scripts/simulator.py                 # 6 robots, planner in its own process
    python scripts/simulator.py --robots 8 --person
    python scripts/simulator.py --in-process    # planner in this process (for comparison)

Controls: left-drag draws walls, right-drag erases, drag a robot or a goal to
move it, Space pauses (S steps while paused), P starts or stops a person walking
across, R restarts, N makes a new layout, Esc quits.
"""
from __future__ import annotations

import argparse
import gc
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, default=6)
    ap.add_argument("--rows", type=int, default=14)
    ap.add_argument("--cols", type=int, default=22)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--person", action="store_true", help="start with a person walking across")
    ap.add_argument("--map", help="floor-plan image: dark pixels become walls, stretched over --cols × --rows")
    ap.add_argument("--budget-ms", type=float, default=100, help="planner time per job")
    ap.add_argument("--in-process", action="store_true", help="plan in this process instead of a worker")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--cut", choices=["per-robot", "shared"], default="per-robot",
                    help="commit cut for replans (K switches it while running)")
    ap.add_argument("--no-eager", action="store_true", help="plan on ticks only (E switches it while running)")
    ap.add_argument("--horizon", type=int, default=2, help="moves each robot commits to while the planner works")
    ap.add_argument("--no-predict", action="store_true",
                    help="only plan around where the person is now (F switches it while running)")
    ap.add_argument("--margin", type=int, default=0, help="cells around the person that robots don't enter")
    args = ap.parse_args()

    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    from engine import default_planner
    from engine.worker import PlannerWorker
    from sim.app import Settings, SimApp
    from sim.draw import H, W, Renderer

    walls = None
    if args.map:
        from perception.floorplan import load_floorplan
        walls = frozenset(load_floorplan(args.map, args.cols, args.rows))
    settings = Settings(rows=args.rows, cols=args.cols, robots=args.robots, seed=args.seed,
                        person=args.person, budget_s=args.budget_ms / 1000, walls=walls,
                        cut=args.cut, eager=not args.no_eager, horizon=args.horizon,
                        predict=not args.no_predict, person_margin=args.margin)
    worker = None
    if args.in_process:
        planner = default_planner(settings.budget_s)
    else:
        worker = PlannerWorker(budget_s=settings.budget_s)
        worker.wait_ready()
        planner = worker
    app = SimApp(settings, planner=planner)
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("v3 live replanning")
    renderer = Renderer(app)
    clock = pygame.time.Clock()
    gc.collect()
    gc.freeze()            # keep start-up objects out of later collections (long pauses, see PLAN.md)
    keys = {pygame.K_SPACE: "space", pygame.K_s: "s", pygame.K_p: "p", pygame.K_r: "r", pygame.K_n: "n",
            pygame.K_k: "k", pygame.K_e: "e", pygame.K_f: "f"}
    try:
        running = True
        while running:
            dt = clock.tick(args.fps) / 1000
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    running = False
                elif e.type == pygame.KEYDOWN and e.key in keys:
                    seed = app.settings.seed
                    app.key(keys[e.key])
                    if app.settings.seed != seed or e.key == pygame.K_r:
                        renderer.layout()
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button in (1, 3):
                    app.press(renderer.cell_at(*e.pos), e.button)
                elif e.type == pygame.MOUSEMOTION:
                    app.motion(renderer.cell_at(*e.pos))
                elif e.type == pygame.MOUSEBUTTONUP and e.button in (1, 3):
                    app.release(renderer.cell_at(*e.pos))
            app.update(min(dt, 0.1))
            screen.blit(renderer.frame(), (0, 0))
            pygame.display.flip()
    finally:
        pygame.quit()
        if worker is not None:
            worker.close()


if __name__ == "__main__":
    main()
