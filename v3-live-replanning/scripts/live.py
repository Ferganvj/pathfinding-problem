"""The live window (M5): camera → map → replan, with virtual robots.

    python scripts/live.py --virtual                                   # no camera needed
    python scripts/live.py --device 0 --camera camera.json [--table table.json]

With a camera: point it down at the table with the four corner markers in view,
clear the table, and press B to take the reference photo. Then put boxes down,
move a hand over the table, cover a corner marker: the robots replan, hold, or
stop. --virtual runs the same loop on the rendered rig instead, changed by mouse.

Keys
  B            take the reference (the table must be empty)
  Space        pause or resume the robots
  G            new goals for every robot
  K            switch the commit cut: per-robot or shared
  E            switch eager planning on or off
  F            switch prediction (forecast moving things) on or off
  Esc          quit
  Drag a goal ring on the map to move it.
  7 8 9 0      perception options: local lighting, robot shadows, new edges, marker retry
  M            the learned floor model on or off
  Middle click on a map cell: "the map is wrong here" (a training case)
  U            use the new model that is waiting (with a real camera it asks first)
Virtual table only (mouse on the camera view)
  Left click   put a box down          Right click   take a box away
  Hold H       a hand follows the mouse
  C            cover two corner markers (the table pose is lost)
  L            dim or restore the light
  1 … 6        realism effects: shadows, uneven light, drifting light, flicker, blur, compression
  O            next box colour: cardboard, grey, table-like
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learn import one_thread  # noqa: E402

one_thread()                                                # before numpy is imported: see learn/__init__.py


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--virtual", action="store_true", help="the rendered rig instead of a camera")
    ap.add_argument("--device", default="0", help="camera index or stream URL")
    ap.add_argument("--camera", help="camera.json from scripts/calibrate.py (required with a real camera)")
    ap.add_argument("--table", help="table.json (default: the 12 × 8 example rig)")
    ap.add_argument("--robots", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--delay-ms", type=float, default=60, help="virtual table: simulated camera delay")
    ap.add_argument("--budget-ms", type=float, default=100, help="planner time per job")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--cut", choices=["per-robot", "shared"], default="per-robot",
                    help="commit cut for replans (K switches it while running)")
    ap.add_argument("--no-eager", action="store_true", help="plan on ticks only (E switches it while running)")
    ap.add_argument("--horizon", type=int, default=2, help="moves each robot commits to while the planner works")
    ap.add_argument("--predict", action="store_true",
                    help="plan around where moving things are heading (F switches it while running)")
    ap.add_argument("--realism", default="off", choices=["off", "indoor", "phone", "harsh"],
                    help="virtual table: how real the rendered camera looks (1-6 switch effects)")
    ap.add_argument("--perception", default="all", choices=["all", "reference"],
                    help="all options on (default) or the M4 reference pipeline (7-0 and M switch options)")
    ap.add_argument("--no-improve", action="store_true",
                    help="don't collect cases and retrain the floor model in the background")
    ap.add_argument("--learn-dir", default=str(Path(__file__).resolve().parent.parent / "data" / "learn"),
                    help="where cases and model versions are kept")
    ap.add_argument("--frames", type=int, default=0, help="quit after this many window frames (for tests)")
    ap.add_argument("--screenshot", help="save the last window frame to this PNG")
    args = ap.parse_args(argv)

    import pygame

    from engine.worker import PlannerWorker
    from live.app import LiveApp, LiveSettings
    from live.draw import CAM_H, CAM_W, H, W, LiveView
    from perception.rig import CameraModel, TableSpec, pixels_to_plane

    if args.virtual:
        from perception.synth import Realism, Renderer, default_rig
        from sources.virtual import VirtualTable
        spec, cam, pose = default_rig()
        source = VirtualTable(Renderer(spec, cam, pose, seed=args.seed, realism=Realism.preset(args.realism)),
                              fps=30, delay_s=args.delay_ms / 1000)
    else:
        if not args.camera:
            ap.error("--camera camera.json is needed with a real camera (see scripts/calibrate.py), or use --virtual")
        from sources.camera import CameraSource, without_password
        spec = TableSpec.load(args.table) if args.table else TableSpec()
        cam = CameraModel.load(args.camera)
        source = CameraSource(args.device, width=cam.size[0], height=cam.size[1])

    worker = PlannerWorker(budget_s=args.budget_ms / 1000)
    worker.wait_ready()
    settings = LiveSettings(robots=args.robots, seed=args.seed, cut=args.cut, eager=not args.no_eager,
                            horizon=args.horizon, predict=args.predict,
                            improve_dir=None if args.no_improve else args.learn_dir)
    if args.perception == "reference":
        from perception.pipeline import DetectParams
        settings.detect = DetectParams()
    app = LiveApp(source, spec, cam, settings, planner=worker).start()
    if args.virtual:
        app.capture_reference()                          # the virtual table starts empty

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("v3 live: camera → map → replan")
    view = LiveView(spec, cam, app.ids)
    clock = pygame.time.Clock()
    gc.collect()
    gc.freeze()
    from perception.synth import Realism as _R
    effect_keys = dict(zip([pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6], _R.EFFECTS))
    perception_keys = dict(zip([pygame.K_7, pygame.K_8, pygame.K_9, pygame.K_0, pygame.K_m], LiveApp.PERCEPTION_OPTIONS))
    dragging_goal = None
    hand_on = False
    covered = dimmed = False
    frames = 0
    try:
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_b:
                        app.capture_reference()
                    elif ev.key == pygame.K_SPACE:
                        app.paused = not app.paused
                    elif ev.key == pygame.K_g:
                        app.shuffle_goals()
                    elif ev.key == pygame.K_k:
                        app.set_cut("shared" if app.settings.cut == "per-robot" else "per-robot")
                    elif ev.key == pygame.K_e:
                        app.set_eager(not app.settings.eager)
                    elif ev.key == pygame.K_f:
                        app.set_predict(not app.settings.predict)
                    elif ev.key == pygame.K_u and app.improver is not None:
                        app.improver.approve()
                    elif ev.key in perception_keys:
                        app.toggle_perception(perception_keys[ev.key])
                    elif args.virtual and ev.key in effect_keys:
                        on = source.toggle_effect(effect_keys[ev.key])
                        app._say(f"Realism {effect_keys[ev.key]}: {'on' if on else 'off'}")
                    elif args.virtual and ev.key == pygame.K_o:
                        app._say(f"Boxes from now on: {source.cycle_box_colour()}")
                    elif args.virtual and ev.key == pygame.K_h:
                        hand_on = True
                    elif args.virtual and ev.key == pygame.K_c:
                        covered = not covered
                        source.cover_corners(*((0, 1) if covered else ()))
                    elif args.virtual and ev.key == pygame.K_l:
                        dimmed = not dimmed
                        source.set_gain(0.8 if dimmed else 1.0)
                elif ev.type == pygame.KEYUP and args.virtual and ev.key == pygame.K_h:
                    hand_on = False
                    source.set_hand(None)
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    cell = view.screen_to_cell(ev.pos)
                    if cell is not None and ev.button == 2:
                        app.correct(cell)
                    if cell is not None and ev.button == 1:
                        dragging_goal = next((r for r in app.ids if app.engine.goals[r] == cell), None)
                    px = view.screen_to_image(ev.pos)
                    if args.virtual and px is not None and app.perception.tracker.pose is not None:
                        xy = pixels_to_plane(cam, app.perception.tracker.pose, [px])[0]
                        if ev.button == 1:
                            source.place_box(*xy)
                        elif ev.button == 3:
                            source.remove_box_at(*xy)
                elif ev.type == pygame.MOUSEBUTTONUP and dragging_goal is not None:
                    cell = view.screen_to_cell(ev.pos)
                    if cell is not None and not app.engine.set_goal(dragging_goal, cell):
                        app._say(f"Can't put {dragging_goal}'s goal there")
                    dragging_goal = None
            if hand_on:
                px = view.screen_to_image(pygame.mouse.get_pos())
                if px is not None and app.perception.tracker.pose is not None:
                    source.set_hand(*pixels_to_plane(cam, app.perception.tracker.pose, [px])[0])
            app.update()
            snap = app.snapshot
            if snap is None:
                status = "Waiting for the camera"
            elif not app.has_reference:
                status = "Clear the table and press B"
            else:
                status = "Table pose OK" if snap.healthy else f"Stopped: {snap.note}"
            lat = f" · reroute {app.latencies[-1] * 1000:.0f} ms" if app.latencies else ""
            ms = f"{snap.timings['total'] * 1000:.0f} ms" if snap is not None and "total" in snap.timings else "–"
            info = f"camera {app.camera_fps:.0f} fps, {app.frame_age() * 1000:.0f} ms old · perception {ms}{lat}"
            status += f" · {app.modes}"
            helpers = "B reference · Space pause · G goals · K cut · E eager · F predict · 7–0, M perception · drag a goal ring · middle-click: map wrong here"
            if args.virtual:
                helpers += " · click/right-click: box · H hand · C cover · L light · 1–6 realism · O colour"
            opts = ", ".join(o.replace("robot_", "").replace("marker_", "") for o in app.perception_options()) or "none"
            caption = (f"Virtual table · realism: {', '.join(source.realism.active()) or 'off'} · boxes: "
                       f"{source.box_colour}" if args.virtual else f"Camera {without_password(args.device)}") + f" · perception: {opts}"
            learning = [f"Learning: {app.improver.state}"] if app.improver is not None else []
            view.draw(screen, app.frame.image if app.frame is not None else None, snap, app.engine,
                      app.perception.tracker.pose, status=status, info=info,
                      caption=caption,
                      log=learning + [line.text for line in app.log], help_line=helpers)
            pygame.display.flip()
            clock.tick(args.fps)
            frames += 1
            if args.frames and frames >= args.frames:
                running = False
        if args.screenshot:
            pygame.image.save(screen, args.screenshot)
    finally:
        app.stop()
        worker.close()
        pygame.quit()


if __name__ == "__main__":
    main()
