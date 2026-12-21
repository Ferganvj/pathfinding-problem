"""Session logging, floor-plan images and the calibration tool."""
import json
import os

import cv2
import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from perception import floorplan
from perception.calibrate import board_image, board_size_mm
from perception.logger import SessionLogger
from perception.pipeline import Perception
from perception.rig import CameraModel, Pose, TableSpec
from perception.synth import Box, Renderer, Robot, Scene, default_rig, render_board
from sources.replay import ReplaySource
from world import BLOCKED

SPEC, CAM, POSE = default_rig()


@pytest.fixture(scope="module")
def renderer():
    return Renderer(SPEC, CAM, POSE, seed=8)


def test_a_logged_session_replays_with_its_timestamps_and_metadata(tmp_path, renderer):
    cam_file = tmp_path / "camera.json"
    CAM.save(cam_file)
    with SessionLogger(tmp_path / "sessions", session="s1", lighting="desk lamp", calibration=cam_file,
                       table=SPEC, every=2) as log:
        for i in range(5):
            log.log(i / 30, renderer.render(Scene()))
    d = tmp_path / "sessions" / "s1"
    meta = json.loads((d / "meta.json").read_text())
    assert meta["frames"] == 3 and meta["lighting"] == "desk lamp" and len(meta["calibration"]["sha256"]) == 64
    assert meta["table"]["cols"] == 12
    got = list(ReplaySource(d))
    assert [round(t, 3) for t, _ in got] == [0.0, round(2 / 30, 3), round(4 / 30, 3)]
    with pytest.raises(FileExistsError):
        SessionLogger(tmp_path / "sessions", session="s1")


def test_floor_plan_dark_pixels_become_walls(tmp_path):
    img = np.full((80, 120), 255, np.uint8)
    img[0:10, 0:10] = 0                          # cell (0, 0) fully dark
    img[40:50, 60:62] = 0                        # a sliver: 20 % of cell (6, 4), below the 25 % default
    img[70:80, 110:120] = 30                     # cell (11, 7)
    p = tmp_path / "plan.png"
    Image.fromarray(img).save(p)
    assert floorplan.load_floorplan(p, cols=12, rows=8) == {(0, 0), (11, 7)}
    assert (6, 4) in floorplan.load_floorplan(p, cols=12, rows=8, min_share=0.1)


def test_floor_plan_refuses_huge_images(tmp_path, monkeypatch):
    p = tmp_path / "big.png"
    Image.new("L", (300, 300), 255).save(p)
    monkeypatch.setattr(floorplan, "MAX_PIXELS", 50_000)
    with pytest.raises(ValueError, match="limited"):
        floorplan.load_floorplan(p, 10, 10)


def test_the_simulator_runs_on_a_floor_plan(tmp_path):
    from engine import deterministic_planner
    from sim.app import Settings, SimApp
    walls = frozenset({(x, 4) for x in range(0, 10)} | {(5, y) for y in range(0, 3)})
    app = SimApp(Settings(rows=8, cols=12, robots=3, walls=walls), planner=deterministic_planner(2000))
    assert app.engine.walls == set(walls)
    for _ in range(600):
        app.update(0.1)
        if app.engine.arrived:
            break
    assert app.engine.arrived


def test_calibration_tool_end_to_end(tmp_path, renderer):
    from scripts import calibrate as tool
    tool.main(["board", "--out", str(tmp_path / "board.png"), "--px-per-mm", "8"])
    assert cv2.imread(str(tmp_path / "board.png")).shape[:2] == (int(board_size_mm()[1] * 8), int(board_size_mm()[0] * 8))
    tool.main(["markers", "--out", str(tmp_path / "markers.png"), "--robots", "3"])
    # photos of the board → camera.json
    photos = tmp_path / "photos"
    photos.mkdir()
    rng = np.random.default_rng(2)
    bw, bh = board_size_mm()
    for i in range(24):
        d = rng.uniform(330, 520)
        cx, cy = rng.uniform(-0.25, 0.25, 2) * d
        p = Pose.looking_down((bw / 2 - cx, bh / 2 - cy), d, tilt_deg=tuple(rng.uniform(-30, 30, 2)), yaw_deg=rng.uniform(-30, 30))
        cv2.imwrite(str(photos / f"{i:02d}.png"), render_board(CAM, p, board_image(8), (bw, bh), rng))
    tool.main(["camera", "--images", str(photos), "--out", str(tmp_path / "camera.json")])
    cam = CameraModel.load(tmp_path / "camera.json")
    assert cam.rms_px < 0.5
    # empty-table clip → reference.png, then detection with that reference
    clip = tmp_path / "empty"
    clip.mkdir()
    for i in range(6):
        cv2.imwrite(str(clip / f"{i:06d}.png"), renderer.render(Scene()))
    tool.main(["reference", str(clip), "--camera", str(tmp_path / "camera.json"), "--frames", "6",
               "--out", str(tmp_path / "reference.png")])
    per = Perception(SPEC, cam)
    per.tracker.update(per.markers(renderer.render(Scene()))[0])
    per.set_reference_image(cv2.imread(str(tmp_path / "reference.png")))
    scene = Scene(boxes=[Box(260, 160, 340, 240)], robots=[Robot(10, 75, 75)])
    snap = None
    for i in range(12):
        snap = per.process(renderer.render(scene), i / 30)
    assert sorted(snap.cells(BLOCKED)) == [(5, 3), (5, 4), (6, 3), (6, 4)]
    assert snap.robots[10].cell == (1, 1)


def test_the_replay_script_runs_the_synthetic_session(capsys):
    from scripts import replay
    replay.main(["--synthetic"])
    out = capsys.readouterr().out
    assert "robots arrived: True" in out and "never fully blocked" not in out
