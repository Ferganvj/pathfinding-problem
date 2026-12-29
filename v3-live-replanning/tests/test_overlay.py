"""M9: virtual robots in the recorded video, and mapping outdoors."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from mapping.app import RoomApp, RoomSettings
from mapping.mapper import MapperParams, RoomMapper, around, outdoors, score
from mapping.overlay import Overlay, rgb, turn_upright, turned
from mapping.room import STREET_WALK, Block, Drift, Room, RoomWalk, flat, street
from mapping.walk import StrayWalk, write_stray
from world import FREE

ROOT = Path(__file__).resolve().parents[1]
SMALL = ((1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0))


def positions(walk) -> np.ndarray:
    return np.array([walk.told_pose(i)[1] for i in range(len(walk))])


def pixel(K, R, p, w):
    c = R.T @ (np.asarray(w, float) - p)
    return K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2], c[2]


# --- which way up, and where things land ------------------------------------------------------

def test_the_picture_is_turned_upright_with_its_camera():
    walk = RoomWalk(flat(), noise=0)
    f = walk.frame(50)
    K0, R0, size0 = turned(f.K, f.R, (256, 192), turn_upright(f.R))
    for held in range(4):                                             # the phone held each way round
        K, R, (w, h) = turned(K0, R0, size0, held)
        point = f.p + R @ np.array([0.3, 0.2, 2.0])
        u, v, _ = pixel(K, R, f.p, point)
        img = np.zeros((h, w), np.uint8)
        img[int(v), int(u)] = 1
        k = turn_upright(R)
        K2, R2, size = turned(K, R, (w, h), k)
        up = np.rot90(img, k)
        assert up.shape == size[::-1] and (R2.T @ [0, 1, 0])[1] < -0.7        # up is up
        u2, v2, _ = pixel(K2, R2, f.p, point)
        y, x = np.argwhere(up)[0]
        assert abs(x + 0.5 - u2) <= 1 and abs(y + 0.5 - v2) <= 1


@pytest.fixture(scope="module", params=[0.0, 0.06], ids=["level", "sloping"])
def driven(request):
    walk = RoomWalk(flat(), noise=0.0, drift=Drift(hill=request.param))
    params = MapperParams(follow_slope=request.param > 0)
    app = RoomApp(RoomMapper(params, around(positions(walk))), RoomSettings(goals="ahead", speeds=(2, 3)))
    seen = []
    for i in range(200):
        f = walk.frame(i)
        app.step(f)
        if i >= 50 and i % 6 == 0:                                    # goals change, so draw at once
            f.picture = walk.view(i, 960)
            plain = Overlay(app, 960, ()).draw(f)
            seen.append((f, plain, Overlay(app, 960, ("routes",)).draw(f), Overlay(app, 960, ("robots",)).draw(f),
                         dict(app.engine.goals), {r: app.robot_xy(r, f.t) for r in app.ids},
                         {r: set((app.engine.plan_paths or {}).get(r, [])) for r in app.ids}))
    return app, seen


def in_view(app, f, picture, x, z, up=0.0):
    """Where a point `up` metres above the floor is in the finished picture; None if hidden or outside it."""
    h, w = picture.shape[:2]
    s, k = max(h, w) / 256, turn_upright(f.R)
    K, R, _ = turned(np.diag([s, s, 1.0]) @ f.K, f.R, (256 * s, 192 * s), k)
    u, v, far = pixel(K, R, f.p, (x, app.mapper.height_at(x, z) + up, z))
    if not (0.8 < far < 3.5 and 20 < u < w - 20 and 20 < v < h - 20):
        return None
    near = np.rot90(f.depth, k)[int(v / s) - 2:int(v / s) + 3, int(u / s) - 2:int(u / s) + 3].min()
    return (int(u), int(v)) if near > far - 0.03 else None


def test_goals_are_drawn_where_they_are_on_the_floor(driven):
    app, seen = driven
    m, checked = app.mapper, 0
    for f, plain, routes, _, goals, at, paths in seen:
        for i, r in enumerate(app.ids):
            g = goals[r]
            if any(g == goals[q] or g in paths[q] or np.hypot(at[q][0] - g[0] - 0.5, at[q][1] - g[1] - 0.5) < 1.5
                   for q in app.ids if q != r):
                continue                                              # another robot's line may be on top
            spot = in_view(app, f, plain, *(m.origin + (np.array(g) + 0.5) * m.params.cell))
            if spot:
                c = routes[spot[1], spot[0]].astype(float)
                assert np.abs(c - rgb(i)).max() < 60, (f.t, r, c, rgb(i))
                checked += 1
    assert checked >= 5


def test_robots_are_drawn_where_they_are_and_hidden_by_what_is_nearer(driven):
    app, seen = driven
    checked = 0
    for f, plain, _, robots, _, at, _ in seen:
        for r in app.ids:
            spot = in_view(app, f, plain, *(app.mapper.origin + np.array(at[r]) * app.mapper.params.cell), up=0.15)
            if spot:
                part = np.s_[spot[1] - 6:spot[1] + 7, spot[0] - 6:spot[0] + 7]
                assert (np.abs(robots[part].astype(int) - plain[part]).max(axis=2) > 8).mean() > 0.8, (f.t, r)
                checked += 1
    assert checked >= 3
    f, plain, *_ = seen[-1]
    depth = f.depth
    f.depth = np.full_like(depth, 0.3)                                # a hand in front of the lens
    try:
        assert np.abs(Overlay(app, 960, ("robots", "routes", "map")).draw(f).astype(int) - plain).max() <= 1
    finally:
        f.depth = depth


def test_layers_can_be_switched(driven):
    app, seen = driven
    assert any(not np.array_equal(plain, routes) for _, plain, routes, *_ in seen)
    f, plain, *_ = seen[0]
    assert not np.array_equal(plain, Overlay(app, 960, ("caption",)).draw(f))
    with pytest.raises(ValueError, match="unknown layers"):
        Overlay(app, 960, ("robot",))


# --- the recording's own video ----------------------------------------------------------------

def write_video(path, shades, size=(320, 240)):
    v = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    assert v.isOpened()
    for s in shades:
        v.write(np.full((size[1], size[0], 3), s, np.uint8))
    v.release()


def test_each_picture_goes_with_its_own_line(tmp_path):
    frames = [f for f, _ in zip(RoomWalk(Room(4.0, 4.0, []), path=SMALL).frames(), range(12))]
    write_stray(tmp_path, frames, image_size=(320, 240))
    with pytest.raises(FileNotFoundError, match="rgb.mp4"):
        next(StrayWalk(tmp_path).frames(video=True))
    write_video(tmp_path / "rgb.mp4", [20 * i for i in range(12)])
    (tmp_path / "depth" / "000003.png").unlink()                      # a missing depth picture shifts nothing
    for every in (1, 2, 3):
        got = list(StrayWalk(tmp_path, every=every).frames(video=True))
        want = [i for i in range(0, 12, every) if i != 3]
        assert [round(f.picture.mean() / 20) for f in got] == want
        assert np.allclose([f.t for f in got], [frames[i].t for i in want]) and all(f.real for f in got)
    assert all(f.picture is None for f in StrayWalk(tmp_path).frames())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_command_writes_an_upright_video(tmp_path):
    walk = RoomWalk(Room(4.0, 4.0, [Block(2.0, 2.0, 0.5, 0.5)]), path=SMALL)
    rec, n = tmp_path / "rec", 60
    write_stray(rec, [walk.frame(i) for i in range(n)], image_size=(640, 480))
    v = cv2.VideoWriter(str(rec / "rgb.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    for i in range(n):
        v.write(cv2.cvtColor(walk.view(i, 640), cv2.COLOR_RGB2BGR))
    v.release()
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts" / "augment.py"), *map(str, a)],
                                    capture_output=True, text=True, timeout=120)
    r = run(rec, "--size", 480, "--robots", 2, "--hide", "inset")
    assert r.returncode == 0, r.stdout + r.stderr
    cap = cv2.VideoCapture(str(tmp_path / "rec-robots.mp4"))
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (360, 480)
    assert abs(cap.get(cv2.CAP_PROP_FRAME_COUNT) - n) <= 1
    r = run(rec, "--out", tmp_path / "nowhere" / "x.mp4", "--size", 480)
    assert r.returncode == 1 and "Traceback" not in r.stderr
    (rec / "rgb.mp4").unlink()
    r = run(rec)
    assert r.returncode == 1 and "no rgb.mp4" in r.stdout


# --- outdoors ---------------------------------------------------------------------------------

def walked(hill, params, noise=0.02):
    walk = RoomWalk(street(), path=STREET_WALK, noise=noise, drift=Drift(hill=hill))
    m = RoomMapper(params, around(positions(walk)))
    for f in walk.frames():
        m.add(f)
    return m, score(m, walk.room)


def road_called_free(m, hill) -> int:
    s, tilt = m.states(), np.cos(np.arctan(hill))
    return sum(s[m.cell_of(x, z * tilt)[::-1]] == FREE for x in np.arange(3.0, 5, 0.25) for z in np.arange(1, 22, 0.25))


@pytest.mark.parametrize("hill", [0.0, 0.05, 0.08])
def test_the_road_is_never_floor(hill):
    m, r = walked(hill, outdoors())
    assert r["missed"] == 0 and road_called_free(m, hill) == 0
    assert np.allclose(m.slope, [0, hill], atol=0.02)
    assert r["free_found"] > 0.25 * r["truly_free"]


def test_the_indoor_settings_are_not_for_slopes():
    """Why `--outdoors` exists: without it, a sloping street's road counts as floor."""
    m, r = walked(0.05, MapperParams())
    assert road_called_free(m, 0.05) > 20


def test_the_map_covers_the_whole_walk():
    room = Room(3.0, 30.0, [])
    walk = RoomWalk(room, path=((1.5, 2.0), (1.5, 27.0)), fps=4)
    m = RoomMapper(None, around(positions(walk)))
    for f in walk.frames():
        m.add(f)
    assert m.cut_off == 0 and m.rows * m.params.cell > 30 and m.cols * m.params.cell < 12
