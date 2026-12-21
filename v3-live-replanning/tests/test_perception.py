"""Perception tests on rendered frames (perception/synth.py), where the truth is exact.

The session test is the M4 "done when": a recorded clip produces the expected
grid frame by frame. It runs twice: on the raw frames, and after a round trip
through an MJPG video file, read back with ReplaySource.
"""
import json
import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from perception.calibrate import board_image, board_size_mm, calibrate
from perception.cells import CLEAR, MOVING, OCCUPIED, CellFilter, FilterParams, inflate, inflation_cells
from perception.pipeline import DetectParams, Perception
from perception.rig import CameraModel, Pose, TableSpec, pixels_to_plane, project
from perception.scenario import FPS, REFERENCE_FRAMES, box_cells, hand_cells, score_session, table_session
from perception.synth import Box, Hand, Renderer, Robot, Scene, default_rig, render_board
from perception.table import TableTracker
from sources.replay import ReplaySource, write_video
from world import BLOCKED, FREE, UNKNOWN

SPEC, CAM, POSE = default_rig()


@pytest.fixture(scope="module")
def renderer():
    return Renderer(SPEC, CAM, POSE, seed=3)


@pytest.fixture(scope="module")
def session(renderer):
    truth = table_session()
    return truth, [renderer.render(t.scene) for t in truth]


def fresh(renderer, frames=None):
    per = Perception(SPEC, CAM)
    empty = frames or [renderer.render(Scene()) for _ in range(5)]
    ok, msg = per.capture_reference(empty)
    assert ok, msg
    return per


def settle(per, renderer, scene, n=12):
    snap = None
    for i in range(n):
        snap = per.process(renderer.render(scene), i / FPS)
    return snap


# --- calibration and pose ---------------------------------------------------------------

def test_calibration_recovers_the_lens():
    bw, bh = board_size_mm()
    img = board_image(8)
    rng = np.random.default_rng(1)
    views = []
    while len(views) < 30:
        d = rng.uniform(330, 520)
        cx, cy = rng.uniform(-0.25, 0.25, 2) * d
        p = Pose.looking_down((bw / 2 - cx, bh / 2 - cy), d, tilt_deg=tuple(rng.uniform(-30, 30, 2)),
                              yaw_deg=rng.uniform(-30, 30))
        views.append(render_board(CAM, p, img, (bw, bh), rng))
    res = calibrate(views)
    assert res.views_used >= 12
    assert res.rms_px < 0.5
    assert abs(res.camera.K[0, 0] / CAM.K[0, 0] - 1) < 0.01
    # what matters: with the calibrated model, image points land on the right spot of the table
    renderer = Renderer(SPEC, CAM, POSE, seed=5)
    table, _ = Perception(SPEC, res.camera).markers(renderer.render(Scene()))
    est = TableTracker(SPEC, res.camera).update(table)
    assert est.healthy
    xs, ys = np.meshgrid(np.linspace(0, SPEC.width_mm, 13), np.linspace(0, SPEC.height_mm, 9))
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)
    px = project(CAM, POSE, pts)                                  # where the true camera sees them
    back = pixels_to_plane(res.camera, est.pose, px)              # where the calibrated model puts them
    assert np.hypot(*(back - pts[:, :2]).T).max() < 2.0           # mm


def test_calibration_needs_enough_views():
    with pytest.raises(ValueError):
        calibrate([np.full((720, 1280), 128, np.uint8)] * 3)


def test_table_pose_from_corner_markers(renderer):
    per = Perception(SPEC, CAM)
    table, _ = per.markers(renderer.render(Scene()))
    res = TableTracker(SPEC, CAM).update(table)
    assert res.healthy and res.markers == 4 and res.rms_px < 0.5
    assert np.linalg.norm(res.pose.centre - POSE.centre) < 5.0


def test_pose_survives_one_hidden_corner_but_not_two(renderer):
    per = Perception(SPEC, CAM)
    t1 = TableTracker(SPEC, CAM)
    table, _ = per.markers(renderer.render(Scene(cover_corners=(2,))))
    assert t1.update(table).healthy
    table, _ = per.markers(renderer.render(Scene(cover_corners=(0, 3))))
    assert not TableTracker(SPEC, CAM).update(table).healthy


def test_pose_lock_ignores_noise_and_follows_a_moved_camera(renderer):
    per = Perception(SPEC, CAM)
    tr = TableTracker(SPEC, CAM)
    first = None
    for _ in range(5):
        res = tr.update(per.markers(renderer.render(Scene()))[0])
        first = first or res.pose
        assert res.pose is first                    # locked: not re-estimated from noise
    bumped = Renderer(SPEC, CAM, Pose.looking_down((325, 185), 790, tilt_deg=(2, -6), yaw_deg=3), seed=4)
    moved = [tr.update(per.markers(bumped.render(Scene()))[0]).moved for _ in range(tr.move_frames)]
    assert moved == [False] * (tr.move_frames - 1) + [True]
    assert np.linalg.norm(tr.pose.centre - first.centre) > 5


def test_parallax_correction_puts_robots_where_they_are(renderer):
    per = fresh(renderer)
    robots = [Robot(10, 25, 25), Robot(11, 575, 375, 45), Robot(12, 300, 200, 10)]
    frame = renderer.render(Scene(robots=robots))
    _, seen = per.markers(frame)
    for r in robots:
        c = seen[r.marker_id]
        on_top = pixels_to_plane(CAM, per.tracker.pose, c, SPEC.robot_height_mm).mean(0)
        on_table = pixels_to_plane(CAM, per.tracker.pose, c, 0.0).mean(0)
        assert np.hypot(*(on_top - (r.x, r.y))) < 2.0
        if r.marker_id == 10:                       # far from the camera's axis: parallax is large
            assert np.hypot(*(on_table - (r.x, r.y))) > 15.0


# --- the per-cell filter ---------------------------------------------------------------

def test_cells_start_unknown_block_fast_and_free_slowly():
    f = CellFilter(1, 1, FilterParams(block_frames=2, free_frames=10, unknown_hold=3))
    occ, clr = np.array([[OCCUPIED]]), np.array([[CLEAR]])
    assert f.update(clr)[0, 0] == UNKNOWN
    assert [f.update(occ)[0, 0] for _ in range(2)] == [UNKNOWN, BLOCKED]
    states = [f.update(clr)[0, 0] for _ in range(10)]
    assert states[:9] == [BLOCKED] * 9 and states[9] == FREE


def test_motion_makes_a_cell_unknown_for_a_while():
    f = CellFilter(1, 1, FilterParams(unknown_hold=3))
    for _ in range(10):
        f.update(np.array([[CLEAR]]))
    assert f.update(np.array([[MOVING]]))[0, 0] == UNKNOWN
    after = [f.update(np.array([[CLEAR]]))[0, 0] for _ in range(12)]
    assert after[:2] == [UNKNOWN, UNKNOWN] and after[-1] == FREE


def test_inflation():
    assert inflation_cells(50, 20, 0.0, 100) == 0       # a 20 mm radius fits in half a 50 mm cell
    assert inflation_cells(50, 20, 0.15, 100) == 1      # + 15 mm travelled during 150 ms of latency doesn't
    assert inflation_cells(50, 20, 0.8, 100) == 2
    s = np.zeros((5, 5), np.uint8)
    s[2, 2] = BLOCKED
    s[0, 4] = UNKNOWN
    g = inflate(s, 1)
    assert (g[1:4, 1:4] != FREE).all() and (g[2:4, 1:4] == BLOCKED).all() and g[4, 0] == FREE
    assert g[0, 3] == UNKNOWN and g[1, 4] == UNKNOWN and g[1, 3] == UNKNOWN    # UNKNOWN wins where both grow


# --- detection ---------------------------------------------------------------------

def test_a_small_box_blocks_every_cell_it_touches(renderer):
    per = fresh(renderer)
    snap = settle(per, renderer, Scene(boxes=[Box(240, 140, 262, 162, 25)]))   # 22 mm, over a grid corner
    assert sorted(snap.cells(BLOCKED)) == [(4, 2), (4, 3), (5, 2), (5, 3)]


def test_robots_are_not_obstacles(renderer):
    per = fresh(renderer)
    robots = [Robot(10, 75, 75), Robot(11, 525, 325, 30)]
    snap = settle(per, renderer, Scene(robots=robots))
    assert snap.cells(BLOCKED) == [] and snap.cells(UNKNOWN) == []
    assert {k: v.cell for k, v in snap.robots.items()} == {10: (1, 1), 11: (10, 6)}


def test_the_reference_refreshes_only_when_the_table_is_empty(renderer):
    per = fresh(renderer)
    ok, why = per.refresh_reference(renderer.render(Scene(robots=[Robot(10, 75, 75)])))
    assert not ok and "robots" in why
    ok, why = per.refresh_reference(renderer.render(Scene(boxes=[Box(100, 100, 150, 150)])))
    assert not ok and "not empty" in why
    ok, why = per.refresh_reference(renderer.render(Scene(gain=0.8)))
    assert ok, why


def test_the_reference_must_be_empty(renderer):
    per = Perception(SPEC, CAM)
    ok, why = per.capture_reference([renderer.render(Scene(robots=[Robot(10, 75, 75)]))])
    assert not ok and "robots" in why


def test_no_reference_means_unhealthy(renderer):
    snap = Perception(SPEC, CAM).process(renderer.render(Scene()), 0.0)
    assert not snap.healthy and (snap.states == UNKNOWN).all() and "reference" in snap.note


# --- the session, frame by frame -----------------------------------------------------

def check(report, max_dropped=0.0):
    assert report["missed"] == [], "obstacle cells reported free"
    assert report["false"] == [], "free cells reported blocked"
    assert report["health"] == []
    assert report["robots"] == [], "robots seen in the wrong place"
    assert report["hidden"] == [], "a hidden or missed robot's cell was not UNKNOWN"
    assert len(report["dropped"]) <= max_dropped * report["robot_frames"]


def test_session_frame_by_frame(session):
    truth, frames = session
    check(score_session(truth, frames))


def test_session_after_a_video_round_trip(session, tmp_path):
    truth, frames = session
    path = write_video(tmp_path / "session.avi", frames, FPS)
    replayed = [f for _, f in ReplaySource(path)]
    assert len(replayed) == len(frames)
    # compression costs the odd marker detection (about 2 % here); those frames must still be safe
    check(score_session(truth, replayed), max_dropped=0.05)


def test_session_timing(session):
    """Perception keeps up with 30 fps on this machine (a loose bound; numbers go in the README)."""
    truth, frames = session
    t = np.array(score_session(truth, frames)["times"])
    assert np.median(t) < 1 / FPS


# --- replay sources --------------------------------------------------------------------

def test_replay_reads_an_image_folder_with_timestamps(tmp_path, renderer):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i:06d}.png"), renderer.render(Scene()))
    (tmp_path / "timestamps.json").write_text(json.dumps([0.0, 0.04, 0.07]))
    got = list(ReplaySource(tmp_path))
    assert [round(t, 2) for t, _ in got] == [0.0, 0.04, 0.07] and got[0][1].shape == (720, 1280, 3)


def test_replay_refuses_what_it_cannot_read(tmp_path):
    with pytest.raises(FileNotFoundError):
        ReplaySource(tmp_path / "missing.avi")
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        list(ReplaySource(bad))


# --- end to end: frames → perception → engine ---------------------------------------------

def test_virtual_robots_never_step_into_what_the_camera_reports(session):
    """The session drives the live engine: robots replan around the boxes, stop for the
    hand and the lost pose, never start a move into a BLOCKED or UNKNOWN cell, and arrive."""
    from engine import deterministic_planner
    from engine.live import LiveEngine
    from world.loop import run_loop
    from world.sync import MapSync

    truth, frames = session
    per = Perception(SPEC, CAM)
    assert per.capture_reference(frames[:REFERENCE_FRAMES])[0]
    robots = {"A1": (0, 4), "A2": (5, 0), "A3": (11, 7)}
    goals = {"A1": (11, 4), "A2": (5, 7), "A3": (0, 6)}
    eng = LiveEngine(SPEC.rows, SPEC.cols, set(), robots, goals, planner=deterministic_planner(2000))
    sync = MapSync(eng)
    ticks = stopped_unhealthy = 0
    stream = [(t.t, f) for t, f in zip(truth[REFERENCE_FRAMES:], frames[REFERENCE_FRAMES:])]
    stream += [(stream[-1][0] + (i + 1) / FPS, frames[-1]) for i in range(150)]   # hold the last frame a while
    for step in run_loop(stream, per, eng, sync):
        bad = set(step.snapshot.cells(BLOCKED)) | set(step.snapshot.cells(UNKNOWN))
        bad |= {r.cell for r in step.snapshot.robots.values()}
        if step.ticked:
            ticks += 1
            if not step.snapshot.healthy:
                assert step.started == {}, "a robot started moving while the pose was lost"
                stopped_unhealthy += 1
            for r, cell in step.started.items():
                assert cell not in bad, f"{r} started into {cell}, which the camera reports {step.snapshot.states[cell[1], cell[0]]}"
    assert stopped_unhealthy >= 2
    assert eng.arrived, f"robots at {eng.pos}, goals {eng.goals}"
