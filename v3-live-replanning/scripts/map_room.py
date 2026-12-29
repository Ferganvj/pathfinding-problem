#!/usr/bin/env python3
"""Map a room from a recorded walk, with virtual robots driving on the map as it grows.

    python scripts/map_room.py recording/ --save room.png       # a Stray Scanner recording
    python scripts/map_room.py recording/ --window              # watch it happen
    python scripts/map_room.py --rendered --window              # no phone: the rendered flat
"""
import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", nargs="?", help="folder with odometry.csv and depth/")
    ap.add_argument("--rendered", action="store_true", help="walk through the rendered flat instead")
    ap.add_argument("--save", help="write the finished map as a floor-plan image for the simulator")
    ap.add_argument("--window", action="store_true", help="show the walk at its own speed (Esc closes)")
    ap.add_argument("--cell", type=float, default=0.25, help="size of a planner cell, metres")
    ap.add_argument("--robot-height", type=float, default=0.30, help="metres; robots drive under anything higher")
    ap.add_argument("--outdoors", action="store_true", help="for a street: the ground may slope, and a kerb is a drop")
    ap.add_argument("--robots", type=int, default=4)
    ap.add_argument("--fps", type=float, default=10.0, help="depth pictures used per second")
    args = ap.parse_args()
    if bool(args.recording) == args.rendered:
        ap.error("give a recording folder, or --rendered")

    from mapping.app import RoomApp, RoomSettings, save_plan
    import numpy as np
    from mapping.mapper import MapperParams, RoomMapper, around, outdoors
    from mapping.walk import StrayWalk

    if args.rendered:
        from mapping.room import RoomWalk, flat
        walk = RoomWalk(flat(), fps=args.fps, colour=args.window)
        positions = np.array([walk.told_pose(i)[1] for i in range(len(walk))])
    else:
        try:
            walk = StrayWalk(args.recording)
        except (FileNotFoundError, ValueError) as e:
            print(e)
            return 1
        times = [float(r["timestamp"]) for r in walk.rows]
        rate = (len(times) - 1) / max(1e-6, times[-1] - times[0])
        walk.every = max(1, round(rate / args.fps))
        positions = np.array([[float(r[k]) for k in ("x", "y", "z")] for r in walk.rows])
        print(f"{len(times)} pictures at {rate:.0f} a second; using every {walk.every}")

    kind = outdoors if args.outdoors else MapperParams
    mapper = RoomMapper(kind(cell=args.cell, robot_height=args.robot_height), around(positions))
    app = RoomApp(mapper, RoomSettings(robots=args.robots))
    if args.window:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        from mapping.draw import H, W, RoomRenderer
        pygame.init()
        screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Mapping a room")
        renderer = RoomRenderer(app)
    start = first = None
    used = 0
    for f in walk.frames():
        app.step(f)
        used += 1
        if args.window:
            if start is None:
                start, first = time.monotonic(), f.t
            screen.blit(renderer.frame(), (0, 0))
            pygame.display.flip()
            if any(e.type == pygame.QUIT or e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE
                   for e in pygame.event.get()):
                break
            time.sleep(max(0.0, f.t - first - (time.monotonic() - start)))
    if not used:
        print("No depth pictures could be read from depth/.")
        return 1
    if mapper.floor is None:
        print("The floor was never found. Point the phone at the floor a few metres ahead while walking.")
        return 1
    c, area = app.counts(), mapper.params.cell ** 2
    print(f"Free floor: {c['free'] * area:.1f} m². Cells with something in the way: {c['blocked']}. "
          f"Robots reached {app.arrivals} goals.")
    if mapper.jumps:
        print(f"The phone lost its place {mapper.jumps} time(s); what was mapped after that may not line up.")
    if args.save:
        cols, rows = save_plan(mapper, args.save)
        print(f"Saved {args.save}. Drive in it with:\n"
              f"  python scripts/simulator.py --map {args.save} --cols {cols} --rows {rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
