"""MapSync: perception snapshots driving the live engine."""
import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from engine import deterministic_planner
from engine.live import LiveEngine
from world import BLOCKED, FREE, UNKNOWN, RobotSeen, Snapshot
from world.sync import MapSync

PLANNER = deterministic_planner(2000)


def snap(t, rows=4, cols=6, blocked=(), unknown=(), robots=None, healthy=True):
    s = np.full((rows, cols), FREE, np.uint8)
    for x, y in blocked:
        s[y, x] = BLOCKED
    for x, y in unknown:
        s[y, x] = UNKNOWN
    return Snapshot(t, 0, s, robots=robots or {}, healthy=healthy)


def engine(walls=()):
    return LiveEngine(4, 6, set(walls), {"A": (0, 0), "B": (0, 3)}, {"A": (5, 0), "B": (5, 3)}, planner=PLANNER)


def test_blocked_cells_become_walls_and_go_again():
    eng = engine()
    sync = MapSync(eng)
    sync.apply(snap(0.0, blocked=[(3, 1), (3, 2)]))
    assert {(3, 1), (3, 2)} <= eng.walls
    sync.apply(snap(0.1))
    assert not ({(3, 1), (3, 2)} & eng.walls)


def test_walls_from_a_loaded_map_stay():
    eng = engine(walls=[(2, 2)])
    sync = MapSync(eng)
    sync.apply(snap(0.0, blocked=[(4, 1)]))
    sync.apply(snap(0.1))
    assert (2, 2) in eng.walls and (4, 1) not in eng.walls


def test_unknown_cells_are_temporary_obstacles():
    eng = engine()
    MapSync(eng).apply(snap(0.0, unknown=[(2, 1)]))
    assert eng.dynamic == {(2, 1)} and (2, 1) not in eng.walls and (2, 1) in eng.blocked


def test_an_unhealthy_snapshot_stops_every_robot_and_keeps_the_map():
    eng = engine()
    sync = MapSync(eng)
    sync.apply(snap(0.0, blocked=[(3, 1)]))
    rep = sync.apply(snap(0.1, healthy=False))
    assert rep.stopped == ["A", "B"] and eng.halted == {"A", "B"}
    assert (3, 1) in eng.walls


def test_stale_snapshots_stop_every_robot():
    eng = engine()
    sync = MapSync(eng, stale_s=0.5)
    assert sync.watchdog(0.0) == ["A", "B"]               # nothing seen yet
    sync.apply(snap(1.0))
    assert not eng.halted
    assert sync.watchdog(1.4) == []
    assert sync.watchdog(1.6) == ["A", "B"]


def test_a_robot_under_an_unknown_cell_stops_and_the_others_carry_on():
    eng = engine()
    rep = MapSync(eng).apply(snap(0.0, unknown=[(0, 0)]))
    assert rep.stopped == ["A"] and eng.halted == {"A"}


def test_a_stop_lasts_until_a_good_picture_lifts_it():
    """However few pictures there are, and without the stops piling up."""
    eng = engine()
    sync = MapSync(eng)
    for i in range(5):
        sync.apply(snap(i * 0.03, healthy=False))
    for _ in range(10):
        eng.tick()
    assert eng.pos == {"A": (0, 0), "B": (0, 3)} and not eng.moving
    sync.apply(snap(0.2))
    eng.tick()
    assert len(eng.moving) == 2


def test_robots_the_camera_sees_are_obstacles():
    eng = engine()
    MapSync(eng).apply(snap(0.0, robots={10: RobotSeen((4, 2), (225.0, 125.0))}))
    assert (4, 2) in eng.walls


def test_grid_size_must_match():
    with pytest.raises(ValueError):
        MapSync(engine()).apply(snap(0.0, rows=8, cols=12))
