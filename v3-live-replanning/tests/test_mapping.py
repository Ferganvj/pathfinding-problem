"""M9: mapping a room from a walk."""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine import deterministic_planner
from engine.live import LiveEngine
from mapping.app import RoomApp, RoomSettings, save_plan
from mapping.mapper import MapperParams, RoomMapper, score
from mapping.room import DEPTH_SIZE, FLAT_WALK, Block, Drift, Room, RoomWalk, cast, flat, look, window
from mapping.walk import StrayWalk, WalkFrame, matrix_to_quaternion, quaternion_to_matrix, write_stray
from world import BLOCKED, FREE, UNKNOWN, Snapshot
from world.sync import MapSync

ROOT = Path(__file__).resolve().parents[1]
SMALL = ((1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0))


def small_room(*blocks) -> Room:
    return Room(4.0, 4.0, list(blocks))


def mapped(room, path=SMALL, params=None, **kw) -> RoomMapper:
    m = RoomMapper(params)
    for f in RoomWalk(room, path=path, **kw).frames():
        m.add(f)
    return m


def state_at(m: RoomMapper, x, z) -> int:
    c = m.cell_of(x, z)
    return int(m.states()[c[1], c[0]])


@pytest.fixture(scope="module")
def flat_map():
    return mapped(flat(), path=FLAT_WALK)


# --- positions and files ----------------------------------------------------------------------

def test_rotations_survive_the_file_format():
    rng = np.random.default_rng(1)
    for _ in range(200):
        q = rng.normal(size=4)
        R = quaternion_to_matrix(q)
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
        assert np.allclose(quaternion_to_matrix(matrix_to_quaternion(R)), R)


def test_stray_scanners_axes(tmp_path):
    """A line written by hand from the app's own source: an unturned ARKit camera looks along -z with
    +x to its right, and the app stores its rotation times a half turn about x, so (1, 0, 0, 0)."""
    (tmp_path / "depth").mkdir()
    depth = np.zeros((192, 256), np.uint16)
    depth[96, 128], depth[96, 200], depth[150, 128] = 2000, 2000, 2000       # centre, right, below
    cv2.imwrite(str(tmp_path / "depth" / "000000.png"), depth)
    (tmp_path / "odometry.csv").write_text(
        "timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y\n"
        "12.5, 000000, 0.0, 1.4, 0.0, 1.0, 0.0, 0.0, 0.0, 1440, 1440, 960, 720, , \n")
    f, = StrayWalk(tmp_path).frames()
    assert f.t == 12.5 and np.isclose(f.K[0, 0], 192) and np.isclose(f.K[0, 2], 128)

    def world(v, u):
        z = f.depth[v, u]
        return f.R @ np.array([(u - f.K[0, 2]) / f.K[0, 0] * z, (v - f.K[1, 2]) / f.K[1, 1] * z, z]) + f.p
    assert np.allclose(world(96, 128), [0, 1.4, -2])
    assert world(96, 200)[0] > 0.5                       # right in the picture is +x
    assert world(150, 128)[1] < 1.0                      # lower in the picture is lower in the room


def test_a_recording_gives_the_same_map(tmp_path):
    room = small_room(Block(2.0, 2.0, 0.5, 0.5))
    frames = list(RoomWalk(room, path=SMALL, fps=5).frames())
    assert write_stray(tmp_path, frames) == len(frames) == len(StrayWalk(tmp_path))
    a, b = RoomMapper(), RoomMapper()
    for f in frames:
        a.add(f)
    for f in StrayWalk(tmp_path).frames():
        b.add(f)
    # depth is stored in whole millimetres, so a few cells on an edge may tip over
    assert (a.states() != b.states()).sum() <= 3 and (a.states() == FREE).sum() > 100


def test_recordings_with_problems(tmp_path):
    with pytest.raises(FileNotFoundError, match="odometry.csv"):
        StrayWalk(tmp_path)
    write_stray(tmp_path, [f for f, _ in zip(RoomWalk(small_room(), path=SMALL).frames(), range(4))])
    (tmp_path / "depth" / "000001.png").write_bytes(b"not a picture")
    (tmp_path / "depth" / "000002.png").unlink()
    assert len(list(StrayWalk(tmp_path).frames())) == 2


# --- the renderer -----------------------------------------------------------------------------

def test_drawing_only_where_a_block_can_be_changes_nothing():
    w = RoomWalk(flat(), noise=0)
    size = DEPTH_SIZE
    for i in range(0, len(w), 40):
        R, p = w.true_pose(i)
        solid = w.room.solid(0)
        d1, k1 = cast(solid, p, w.rays @ R.T, 2.5)
        d2, k2 = cast(solid, p, w.rays @ R.T, 2.5, [window(b, p, R, w.K, *size) for b in solid])
        assert np.array_equal(d1, d2) and np.array_equal(k1, k2)


# --- the map ----------------------------------------------------------------------------------

def test_the_flat_is_mapped_without_missing_anything(flat_map):
    r = score(flat_map, flat())
    assert r["missed"] == 0
    assert r["free_found"] >= 0.8 * r["truly_free"] and r["false"] <= 0.12 * r["truly_free"]


def test_unseen_space_is_unknown(flat_map):
    s = flat_map.states()
    assert state_at(flat_map, 1.7, 5.45) != FREE                      # inside the sofa
    assert state_at(flat_map, 8.8, 3.0) == UNKNOWN                   # outside the flat
    assert s[0, 0] == UNKNOWN
    assert (RoomMapper().states() == UNKNOWN).all()                   # before the first picture


def test_robot_height_decides_what_is_in_the_way():
    top = Block(2.0, 2.0, 1.0, 1.0, 0.70, 0.74)                       # a table top without legs
    walk = dict(path=((0.6, 0.6), (3.4, 0.6), (3.4, 3.4), (0.6, 3.4), (0.6, 0.6)), pitch=-25)
    low = mapped(small_room(top), **walk)
    high = mapped(small_room(top), params=MapperParams(robot_height=1.0), **walk)
    assert state_at(low, 2.0, 2.0) != BLOCKED
    assert state_at(high, 2.0, 2.0) == BLOCKED


def test_a_drop_is_in_the_way():
    """Stairs down: seen below the floor, so never free."""
    w = RoomWalk(small_room(), path=((0.6, 2.0), (1.6, 2.0)), noise=0, sweep=20)
    m = RoomMapper()
    for f in w.frames():
        cam = (w.rays * f.depth[..., None]) @ f.R.T + f.p
        ray = w.rays @ f.R.T
        hole = (cam[..., 0] > 2.6) & (np.abs(cam[..., 1]) < 0.01)     # floor beyond x = 2.6 is 0.5 m lower
        f.depth = np.where(hole, (-0.5 - f.p[1]) / np.minimum(ray[..., 1], -1e-3), f.depth).astype(np.float32)
        m.add(f)
    s, blocked = m.states(), 0
    for x in np.arange(2.75, 3.9, 0.25):
        assert state_at(m, x, 2.0) != FREE
        blocked += state_at(m, x, 2.0) == BLOCKED
    assert blocked >= 1 and (s == FREE).sum() > 40


def test_a_person_who_walked_past_fades():
    room = small_room()
    room.person = lambda t: (2.0, 2.2) if t < 4 else None
    m, was = RoomMapper(), 0
    for f in RoomWalk(room, path=SMALL + SMALL).frames():
        m.add(f)
        was = was or state_at(m, 2.0, 2.2) == BLOCKED
    assert was and state_at(m, 2.0, 2.2) == FREE


def test_the_height_may_creep():
    m = mapped(small_room(Block(2, 2, 0.5, 0.5)), path=SMALL * 2, drift=Drift(rise_per_m=0.01))
    assert m.floor > 0.08                                             # it followed
    assert state_at(m, 2.0, 2.0) != FREE and (m.states() == FREE).sum() > 100


def test_losing_its_place_is_reported_and_not_mapped():
    m = RoomMapper()
    frames = list(RoomWalk(small_room(), path=SMALL).frames())[:40]
    for f in frames[:30]:
        assert m.add(f).healthy or m.floor is None
    before = m.hit.copy()
    jump = frames[30]
    jump.p = jump.p + [1.5, 0, 0]
    snap = m.add(jump)
    assert not snap.healthy and "lost its place" in snap.note and m.jumps == 1
    assert np.array_equal(before, m.hit)


def test_a_room_larger_than_the_map_is_reported():
    m = mapped(Room(8.0, 4.0), path=((1.0, 2.0), (4.0, 2.0)), params=MapperParams(size=5.0), fps=5)
    assert m.cut_off > 0
    assert mapped(small_room(), path=SMALL, fps=5).cut_off == 0


# --- robots on the growing map ----------------------------------------------------------------

def test_robots_only_enter_floor_that_was_seen():
    for seed in range(1, 3 if os.environ.get("V3_QUICK") else 6):
        app, furthest = RoomApp(settings=RoomSettings(seed=seed)), 0.0
        for f in RoomWalk(flat(), seed=seed).frames():
            snap = app.step(f)
            for r, c in app.started.items():
                assert snap.states[c[1], c[0]] == FREE, (seed, f.t, r, c)
                furthest = max(furthest, app.mapper.origin[0] + c[0] * app.mapper.params.cell)
            if app.engine is not None and snap.healthy:            # nobody waits for a goal inside furniture
                assert not set(app.engine.goals.values()) & app.sync.camera_walls or f.t < 1
        assert app.arrivals >= 5
        # they followed the walk through the doorway into the second room
        assert furthest > 5.2, seed


def test_no_robot_follows_another_into_a_cell_that_turned_bad():
    """A cell that turns bad under a robot can't be blocked while it is there. The robot behind
    used to enter it in the very tick the first one left."""
    walls = {(x, y) for x in range(8) for y in (0, 2)}
    eng = LiveEngine(3, 8, walls, {"A": (2, 1), "B": (1, 1)}, {"A": (7, 1), "B": (6, 1)},
                     planner=deterministic_planner(2000), speeds={"A": 3, "B": 3})
    sync = MapSync(eng, stale_s=1e9)
    states = np.zeros((3, 8), np.uint8)
    for x, y in walls:
        states[y, x] = BLOCKED
    while "A" not in eng.moving or eng.moving["A"][1] > 1:            # until A is about to leave a cell
        eng.tick()
    cell = eng.pos["A"]
    states[cell[1], cell[0]] = UNKNOWN
    sync.apply(Snapshot(t=1.0, frame=1, states=states))
    for _ in range(12):                                               # no newer snapshot arrives
        eng.tick()
        assert eng.pos["A"] == cell or eng.pos["B"] != cell
        assert eng.moving.get("B", (0, 0, None))[2] != cell
    again = LiveEngine.replay(eng.to_json(), ticks=eng.tick_no, use_recorded_plans=True)
    assert again.pos == eng.pos and again.moved_robots == eng.moved_robots


def test_the_saved_map_opens_in_the_simulator(flat_map, tmp_path):
    from perception.floorplan import load_floorplan
    cols, rows = save_plan(flat_map, tmp_path / "room.png")
    x0, y0, x1, y1 = flat_map.known_box()
    walls = load_floorplan(tmp_path / "room.png", cols, rows)
    s = flat_map.states()[y0:y1, x0:x1]
    assert walls == {(x, y) for y in range(rows) for x in range(cols) if s[y, x] != FREE}


def test_the_command_and_the_window(tmp_path):
    write_stray(tmp_path / "rec", RoomWalk(small_room(), path=SMALL, fps=5).frames())
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts" / "map_room.py"), *map(str, a)],
                                    capture_output=True, text=True, env=env, timeout=120)
    r = run(tmp_path / "rec", "--save", tmp_path / "plan.png", "--robots", 2)
    assert r.returncode == 0, r.stderr
    assert "Free floor" in r.stdout and "--map" in r.stdout and (tmp_path / "plan.png").exists()
    r = run(tmp_path)
    assert r.returncode == 1 and "isn't a Stray Scanner recording" in r.stdout

    import pygame
    from mapping.draw import RoomRenderer
    app = RoomApp(settings=RoomSettings(robots=2))
    view = RoomRenderer(app)
    view.frame()                                                      # before anything was seen
    for f in RoomWalk(small_room(), path=SMALL, colour=True).frames():
        app.step(f)
    assert len(np.unique(pygame.surfarray.array2d(view.frame()))) > 20
