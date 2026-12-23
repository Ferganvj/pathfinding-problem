"""M5's checks on the virtual table: the live loop, stepped frame by frame on a fake clock.

The real done-when for M5 needs a camera; these run the same loop on rendered
frames so the logic is pinned down before the hardware arrives.
"""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from live.app import LiveApp, LiveSettings
from perception.synth import Renderer, default_rig
from sources.virtual import VirtualTable
from world import BLOCKED, UNKNOWN

SPEC, CAM, POSE = default_rig()
FPS = 30.0


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(robots, goals, **kw):
    clk = Clock()
    vt = VirtualTable(Renderer(SPEC, CAM, POSE, seed=5), clock=clk)
    app = LiveApp(vt, SPEC, CAM, LiveSettings(keep_busy=False, **kw), threaded=False, clock=clk,
                  robots=robots, goals=goals)
    ok, why = app.capture_reference()
    assert ok, why
    return app, vt, clk


def run(app, vt, clk, seconds, each=None):
    for _ in range(int(round(seconds * FPS))):
        clk.t += 1 / FPS
        vt.capture()
        app.update()
        if each:
            each()


def centre(cell):
    return (cell[0] + 0.5) * SPEC.cell_mm, (cell[1] + 0.5) * SPEC.cell_mm


def uses(app, cell):
    eng = app.engine
    if eng.plan_paths is None:
        return False
    return any(cell in p[eng.progress[r]:] for r, p in eng.plan_paths.items())


def started_moves(app):
    """Robots that started a move on the last tick: (robot, target)."""
    return {(r, m[2]) for r, m in app.engine.moving.items()}


def test_cells_start_unknown_then_robots_go():
    app, vt, clk = make({"A1": (0, 3)}, {"A1": (11, 3)})
    run(app, vt, clk, 0.2)
    assert (app.snapshot.states == UNKNOWN).all() and app.engine.pos["A1"] == (0, 3)
    run(app, vt, clk, 6.0)
    assert app.engine.pos["A1"] == (11, 3)


def test_a_box_on_a_route_reroutes_within_half_a_second():
    app, vt, clk = make({"A1": (0, 3), "A2": (11, 5)}, {"A1": (11, 3), "A2": (0, 5)})
    run(app, vt, clk, 1.0)
    box = (7, 3)
    assert uses(app, box)
    vt.place_box(*centre(box), size=40)
    t_placed = clk.t
    rerouted = []

    def check():
        if not rerouted and box in app.engine.walls and not uses(app, box):
            rerouted.append(clk.t - t_placed)
    run(app, vt, clk, 1.0, check)
    assert rerouted and rerouted[0] < 0.5, rerouted
    # seen → new plan in force: at most one engine tick (0.1 s) plus one frame
    assert app.latencies and max(app.latencies) <= 0.1 + 1 / FPS + 1e-9
    run(app, vt, clk, 8.0)
    assert app.engine.arrived
    # and taking it away frees the cell again
    vt.remove_box_at(*centre(box))
    run(app, vt, clk, 1.0)
    assert box not in app.engine.walls


def test_a_hand_makes_cells_unknown_and_the_robot_under_it_holds():
    app, vt, clk = make({"A1": (0, 3), "A2": (0, 7)}, {"A1": (11, 3), "A2": (11, 7)}, speeds=(5, 5))
    run(app, vt, clk, 1.2)
    eng = app.engine
    r = eng.moving["A1"][2] if "A1" in eng.moving else eng.pos["A1"]
    ahead = (r[0] + 1, r[1])                     # A1 drives right along row 3
    x, y = (centre(r)[0] + centre(ahead)[0]) / 2, centre(r)[1]
    k = [0]

    def hover():                                 # a real hand is never quite still
        k[0] += 1
        vt.set_hand(x + 8 * np.sin(k[0] * 0.9), y + 6 * np.cos(k[0] * 1.3))
    hover()
    run(app, vt, clk, 0.3, hover)                # the hand arrives; at most the current move finishes
    held_at = app.engine.pos["A1"]
    a2_at = app.engine.pos["A2"]
    run(app, vt, clk, 1.5, hover)
    assert app.snapshot.states[ahead[1], ahead[0]] == UNKNOWN
    assert app.engine.pos["A1"] == held_at == r and "A1" not in app.engine.moving
    assert app.engine.pos["A2"] != a2_at        # a robot away from the hand carries on
    vt.set_hand(None)
    run(app, vt, clk, 8.0)
    assert app.engine.arrived


def test_covering_corner_markers_stops_every_robot_safely():
    app, vt, clk = make({"A1": (0, 3), "A2": (11, 5)}, {"A1": (11, 3), "A2": (0, 5)}, speeds=(3, 3))
    run(app, vt, clk, 1.5)
    vt.cover_corners(0)                          # one marker: three are enough, nothing stops
    pos = dict(app.engine.pos)
    run(app, vt, clk, 0.6)
    assert app.snapshot.healthy and app.engine.pos != pos
    vt.cover_corners(0, 1)                       # two: the pose can't be trusted
    run(app, vt, clk, 0.4)                       # moves already started may finish
    assert not app.snapshot.healthy
    pos = dict(app.engine.pos)
    run(app, vt, clk, 1.5)
    assert app.engine.pos == pos and not app.engine.moving
    assert any("Stop" in line.text for line in app.log)
    vt.cover_corners()
    run(app, vt, clk, 8.0)
    assert app.engine.arrived


def test_a_camera_that_goes_quiet_stops_every_robot():
    app, vt, clk = make({"A1": (0, 3)}, {"A1": (11, 3)})
    run(app, vt, clk, 1.2)
    for _ in range(int(1.2 * FPS)):              # time passes, no frames arrive; a move under way may finish
        clk.t += 1 / FPS
        app.update()
    pos = app.engine.pos["A1"]
    for _ in range(int(1.0 * FPS)):
        clk.t += 1 / FPS
        app.update()
    assert app.engine.pos["A1"] == pos and "A1" not in app.engine.moving


def test_robots_keep_busy_with_new_goals():
    clk = Clock()
    vt = VirtualTable(Renderer(SPEC, CAM, POSE, seed=5), clock=clk)
    app = LiveApp(vt, SPEC, CAM, LiveSettings(robots=3, seed=2, rest_s=0.5), threaded=False, clock=clk)
    assert app.capture_reference()[0]
    goals = dict(app.engine.goals)
    run(app, vt, clk, 12.0)
    assert app.engine.goals != goals


def test_threaded_loop_on_a_live_virtual_table():
    vt = VirtualTable(Renderer(SPEC, CAM, POSE, seed=5), fps=20, delay_s=0.03)
    app = LiveApp(vt, SPEC, CAM, LiveSettings(robots=3, seed=3)).start()
    try:
        deadline = time.monotonic() + 2
        while app.snapshot is None and time.monotonic() < deadline:
            app.update()
            time.sleep(0.01)
        ok, why = app.capture_reference()
        assert ok, why
        pos = dict(app.engine.pos)
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            app.update()
            time.sleep(1 / 60)
        assert app.snapshot.healthy and app.camera_fps > 10
        assert app.engine.pos != pos
        assert 0.03 <= app.frame_age() < 0.5     # the simulated camera delay shows up in the frame age
    finally:
        app.stop()


def test_the_live_window_runs_headless_on_the_virtual_table(tmp_path):
    from scripts import live
    shot = tmp_path / "live.png"
    live.main(["--virtual", "--no-improve", "--frames", "120", "--screenshot", str(shot)])
    assert shot.exists() and shot.stat().st_size > 10_000


def test_the_live_window_needs_a_calibration_for_a_real_camera():
    from scripts import live
    with pytest.raises(SystemExit):
        live.main(["--device", "0"])
