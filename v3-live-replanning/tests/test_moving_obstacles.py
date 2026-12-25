"""M5b: following moving obstacles, forecasting them, and planning around the forecast.

What must hold whatever the forecast says: no robot starts a move into a cell the
obstacle is in (also checked by the random sequences in test_live.py, with right
and wrong forecasts). The rest checks that a good forecast helps.
"""
import os
import random

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import engine.live as live_module
from engine import LiveEngine, deterministic_planner
from planner import Agent, Grid, PlanResult, find_conflict, make_grid, solve, solve_lacam
from planner.cbs import at
from scripts.measure_crossings import DelayedPlanner, run
from sim.app import Settings, SimApp
from sim.person import ScriptedPerson
from tests.test_live import run_until_arrived, safe_tick
from world import BLOCKED, FREE, UNKNOWN, Snapshot
from world.sync import SETTLED_S, MapSync
from world.tracks import Tracker, TrackParams, grow, group_cells, in_ticks

PLANNER = deterministic_planner(2000)


# --- planners: cells that are taken for a while --------------------------------------------

@pytest.mark.parametrize("seed", range(40))
def test_both_planners_stay_out_of_taken_cells(seed):
    rng = random.Random(seed)
    grid = make_grid(8, 12, 0.12, seed)
    cells = rng.sample(grid.free_cells(), 8)
    agents = []
    for i in range(4):
        x, y0, pace = rng.randrange(12), rng.randrange(8), rng.randint(1, 4)
        avoid = {((x, (y0 + t // pace) % 8), t) for t in range(25)}
        agents.append(Agent(f"A{i}", cells[i], cells[4 + i], frozenset(a for a in avoid if a[0] != cells[i])))
    best, quick = solve(grid, agents, 5.0), solve_lacam(grid, agents, 5.0)
    assert best.status == quick.status == "solved" and best.cost <= quick.cost
    for r in (best, quick):
        assert find_conflict(r.paths) is None
        for a in agents:
            assert not any(at(r.paths[a.id], t) == c for c, t in a.avoid)


@pytest.mark.parametrize("planner", [solve, solve_lacam])
def test_a_robot_doesnt_settle_on_a_goal_that_will_be_crossed(planner):
    avoid = frozenset({((3, 0), 6), ((3, 0), 7)})
    r = planner(Grid(2, 5), [Agent("A", (0, 0), (3, 0), avoid)], 2.0)
    p = r.paths["A"]
    assert r.status == "solved" and p[-1] == (3, 0)
    assert at(p, 6) != (3, 0) and at(p, 7) != (3, 0)
    if planner is solve:
        assert r.cost == 8                                  # optimal: onto the goal right after


def test_a_robot_that_cant_stay_clear_has_no_solution():
    everywhere = frozenset(((x, 0), t) for x in range(4) for t in range(1, 4))
    assert solve(Grid(1, 4), [Agent("A", (0, 0), (3, 0), everywhere)], 2.0).status == "no_solution"
    assert solve_lacam(Grid(1, 4), [Agent("A", (0, 0), (3, 0), everywhere)], 2.0).status == "no_solution"


# --- the tracker --------------------------------------------------------------------------

def walk(ticks, step_ticks=4, walls=frozenset(), ends=((0, 7), (21, 7))):
    person = ScriptedPerson(14, 22, ends, step_ticks)
    for k in range(ticks):
        person.tick(set(walls), lambda c: False)
        yield k * 0.1, person


def test_cells_are_grouped_into_objects():
    groups = group_cells([(0, 0), (1, 1), (5, 5), (5, 6), (9, 0)])
    assert sorted(map(sorted, groups)) == [[(0, 0), (1, 1)], [(5, 5), (5, 6)], [(9, 0)]]


@pytest.mark.parametrize("step_ticks", [2, 4, 8])
def test_forecasts_cover_where_a_walking_person_goes(step_ticks):
    tracker, taken, forecasts = Tracker(14, 22), [], []
    for t, person in walk(400, step_ticks):
        tracker.update(person.cells(), t)
        taken.append(person.cells())
        forecasts.append(tracker.forecast())
    hit = total = 0
    for k in range(20, 380):
        if forecasts[k].moving:
            soon = {c for c, a, b in forecasts[k].windows if a <= 1.0 <= b}
            total += len(taken[k + 10])
            hit += len(taken[k + 10] & soon)
    assert sum(bool(f.moving) for f in forecasts) > 0.75 * len(forecasts)
    assert hit / total > 0.75                               # one second ahead, turning round included
    assert len(tracker.tracks) == 1 and tracker.tracks[0].id == 1


def test_something_standing_still_is_not_moving_and_a_person_who_stops_stops_counting():
    tracker = Tracker(14, 22)
    for k in range(20):
        tracker.update({(4, 4), (4, 5)}, k * 0.1)
    assert not tracker.forecast().moving
    tracker = Tracker(14, 22)
    for t, person in walk(40):
        tracker.update(person.cells(), t)
    assert tracker.forecast().moving
    for k in range(10):
        tracker.update(person.cells(), t + 0.1 * (k + 1))
    assert not tracker.forecast().moving and not tracker.forecast().windows


def test_a_forecast_stops_at_walls_and_at_the_edge():
    tracker = Tracker(14, 22)
    wall = {(9, y) for y in range(14)}
    for k in range(14):                                     # straight at the wall, 2 cells/s
        x = k // 5
        tracker.update({(4 + x, 7), (5 + x, 7)} if k % 5 else {(4 + x, 7)}, k * 0.1)
    cells = {c for c, _, _ in tracker.forecast(wall).windows}
    assert cells and max(x for x, _ in cells) == 8
    assert max(x for (x, _), _, _ in tracker.forecast().windows) > 8


def test_two_people_keep_their_own_tracks():
    tracker = Tracker(14, 22)
    for k in range(40):
        x = k // 4
        tracker.update({(x, 3), (20 - x, 9)}, k * 0.1)
    assert sorted(t.id for t in tracker.tracks) == [1, 2]
    right, left = sorted(tracker.tracks, key=lambda t: t.id)
    assert right.velocity[0] > 1.5 and left.velocity[0] < -1.5


def test_a_track_ends_when_the_object_is_gone():
    tracker = Tracker(14, 22, TrackParams(lost_s=0.5))
    tracker.update({(3, 3)}, 0.0)
    tracker.update(set(), 0.4)
    assert len(tracker.tracks) == 1
    tracker.update(set(), 0.6)
    assert not tracker.tracks


def test_forecast_in_ticks_with_a_margin():
    tracker = Tracker(14, 22)
    for t, person in walk(40):
        tracker.update(person.cells(), t)
    fc = tracker.forecast()
    now, windows = in_ticks(fc, 0.1)
    assert now == fc.moving and all(isinstance(a, int) and a < b for _, a, b in windows)
    wide, more = in_ticks(fc, 0.1, margin=1)
    assert wide == grow(now, 1) and {c for c, _, _ in windows} < {c for c, _, _ in more}


# --- the engine ---------------------------------------------------------------------------

def crossing(eng, column, start, pace=3, rows=5):
    """A person walks down `column`: their cells now and the exact forecast, from tick `start`."""
    k = eng.tick_no - start
    if k < 0 or k >= rows * pace:
        eng.set_obstacles([])
        return
    y = k // pace
    eng.set_obstacles([], [(column, y)], [((column, q), q * pace - k, (q + 1) * pace - k) for q in range(y, rows)])


def test_a_robot_gives_way_and_keeps_its_plan():
    """The person crosses right in front of the robot: it waits a moment, no replan needed."""
    eng = LiveEngine(5, 9, set(), {"A": (0, 2)}, {"A": (8, 2)}, planner=PLANNER, speeds={"A": 2})
    while not eng.arrived and eng.tick_no < 60:
        crossing(eng, 4, start=1)
        safe_tick(eng)
    assert eng.arrived and eng.yields > 0 and eng.plan_version <= 2
    assert not any(h.held for h in eng.history)              # the shield never had to step in


def test_the_same_crossing_without_a_forecast_needs_the_shield_or_a_detour():
    eng = LiveEngine(5, 9, set(), {"A": (0, 2)}, {"A": (8, 2)}, planner=PLANNER, speeds={"A": 2})
    while not eng.arrived and eng.tick_no < 60:
        y = eng.tick_no // 3
        eng.set_obstacles([(4, y)] if 0 <= y < 5 else [])
        safe_tick(eng)
    assert eng.arrived and eng.yields == 0 and eng.plan_version > 1


def test_planned_waits_are_kept_only_while_there_is_a_reason():
    """In a corridor with a side pocket, the person comes the other way. The robot must
    wait in the pocket; without the person it doesn't wait at all."""
    walls = {(x, 0) for x in range(7) if x != 2}
    def corridor(person):
        eng = LiveEngine(2, 7, set(walls), {"A": (0, 1)}, {"A": (6, 1)}, planner=PLANNER, speeds={"A": 2})
        while not eng.arrived and eng.tick_no < 80:
            k = eng.tick_no
            x = 6 - k // 3
            if person and x >= 0:
                eng.set_obstacles([], [(x, 1)], [((q, 1), max(0, (6 - q) * 3 - k), (7 - q) * 3 - k) for q in range(x, -1, -1)])
            else:
                eng.set_obstacles([])
            before = eng.pos["A"]
            safe_tick(eng)
            if person and x >= 0:
                assert eng.pos["A"] != (x, 1) or before == (x, 1), "met the person in the corridor"
        return eng
    met, alone = corridor(True), corridor(False)
    assert met.arrived and alone.arrived
    assert any(m == (2, 0) for h in [met] for p in [h.record["plans"]] for q in p for m in map(tuple, q["paths"]["A"]))
    assert alone.tick_no <= 13 < met.tick_no


def test_the_shield_ignores_the_forecast():
    """The person is in the robot's next cell, but the forecast claims they are far away."""
    eng = LiveEngine(1, 6, set(), {"A": (0, 0)}, {"A": (5, 0)}, planner=PLANNER)
    for _ in range(10):
        eng.set_obstacles([], [(2, 0)], [((5, 0), 30, 31)])
        safe_tick(eng)
    assert eng.pos["A"] == (1, 0) and any("A" in h.held for h in eng.history)
    eng.set_obstacles([])
    assert run_until_arrived(eng, 20)


def test_a_forecast_no_plan_fits_falls_back_to_blocked_cells():
    def picky(grid, agents, lacam):                          # finds nothing while there is a forecast
        if any(a.avoid for a in agents):
            return PlanResult(status="timeout"), None
        return PLANNER(grid, agents, lacam)
    eng = LiveEngine(3, 9, set(), {"A": (0, 0)}, {"A": (8, 0)}, planner=picky)
    see = lambda: eng.set_obstacles([], [(4, 0)], [((4, 0), 0, 40)])
    see()
    rep = safe_tick(eng)
    assert eng.reactive and eng.dynamic == {(4, 0)} and not eng.forecast and "forecast" in rep.message
    for _ in range(live_module.REACTIVE_TICKS - 1):
        see()
        assert eng.reactive
        safe_tick(eng)
    assert eng.pos["A"][0] > 4                               # went round where the person is
    see()
    assert not eng.reactive and eng.passing == {(4, 0)}      # and uses forecasts again


def test_replay_with_forecasts_is_exact():
    app = SimApp(Settings(seed=10, robots=8, person=True, predict=True))
    for t in range(150):
        app.service()
        app.step()
        if t == 60:
            app.switch_predict()
        if t == 90:
            app.switch_predict()
    eng = app.engine
    assert eng.yields > 0
    again = LiveEngine.replay(eng.to_json(), planner=PLANNER, ticks=eng.tick_no)
    assert again.pos == eng.pos and again.moving == eng.moving and again.yields == eng.yields
    assert [(h.moved, h.status) for h in again.history] == [(h.moved, h.status) for h in eng.history]


# --- two bugs this milestone turned up -------------------------------------------------------

@pytest.mark.parametrize("predict,delay", [(True, 1), (False, 2)])
def test_changes_faster_than_the_planner_dont_starve_robots(predict, delay):
    """Robots at work while the map changes all the time and plans take a while to arrive.

    With a forecast something changes every tick, and every change used to throw away
    the plan under way, so hardly any was used (11 goals here). Without one, joining
    plan after plan used to pad robots that were behind with waits and commit only to
    those, so they never moved (4 goals)."""
    rng = random.Random(1)
    app = SimApp(Settings(seed=1, person=True, person_step_ticks=2 if delay == 2 else 4, predict=predict),
                 planner=DelayedPlanner(delay))
    eng, goals = app.engine, 0
    for _ in range(400):
        app.service()
        app.step()
        for r in app.ids:
            if eng.pos[r] == eng.goals[r] and r not in eng.moving:
                bad = eng.blocked | eng.passing | set(eng.goals.values()) | set(eng.pos.values())
                free = [(x, y) for y in range(eng.rows) for x in range(eng.cols) if (x, y) not in bad]
                goals += eng.set_goal(r, rng.choice(free))
    assert goals > 30, goals


def test_the_scripted_person_keeps_walking_back_and_forth():
    visits = [person.cell for _, person in walk(400) if person.cell in ((0, 7), (21, 7))]
    turns = sum(a != b for a, b in zip(visits, visits[1:]))
    assert turns >= 3                                        # used to stand still after the first crossing


# --- does it help? ---------------------------------------------------------------------------

def test_prediction_saves_replans_and_keeps_out_of_the_persons_way():
    off = [run(s, False) for s in range(1, 26)]
    on = [run(s, True) for s in range(1, 26)]
    total = lambda rows, k: sum(r[k] for r in rows)
    assert all(r["arrived"] and r["entered"] == 0 and r["watchdog"] == 0 for r in off + on)
    assert min(r["closest"] for r in off + on) >= 1.0 - 1e-6
    assert total(on, "replans") < 0.75 * total(off, "replans")
    assert total(on, "person_waits") < total(off, "person_waits")
    assert total(on, "ticks") < 1.05 * total(off, "ticks")


@pytest.mark.parametrize("predict", [False, True])
def test_a_margin_keeps_robots_from_moving_next_to_the_person(predict):
    app = SimApp(Settings(seed=4, robots=8, person=True, predict=predict, person_margin=1))
    for _ in range(300):
        before = dict(app.engine.moving)
        app.service()
        app.step()
        near = grow(app.person.cells(), 1)
        for r, m in app.engine.moving.items():
            assert r in before or m[2] not in near, (r, m[2])


# --- from the camera's map -----------------------------------------------------------------------

def frame(t, blocked=(), unknown=(), rows=8, cols=12, robots=None):
    s = np.full((rows, cols), FREE, np.uint8)
    for x, y in blocked:
        s[y, x] = BLOCKED
    for x, y in unknown:
        s[y, x] = UNKNOWN
    return Snapshot(t, 0, s, robots=robots or {}, seen_now=s != FREE)


def sweep(sync, box=(), frames=60, fps=30):
    """A hand as the camera shows it: edges UNKNOWN, middle BLOCKED, moving right at 3 cells/s."""
    for i in range(frames):
        x = i * 3 // fps
        hand = [(x + dx, y) for dx in range(3) for y in (3, 4)]
        middle = [c for c in hand if c[0] == x + 1 and c not in box]
        yield i / fps, sync.apply(frame(i / fps, list(box) + middle, [c for c in hand if c[0] != x + 1 and c not in box]),
                                  i / fps)


def test_a_moving_hand_is_one_moving_thing_not_walls():
    eng = LiveEngine(8, 12, set(), {"A": (0, 7)}, {"A": (11, 7)}, planner=PLANNER)
    sync = MapSync(eng, predict=True)
    for t, _ in sweep(sync):
        if t > 0.8:
            assert not eng.walls and not eng.dynamic and len(eng.passing) >= 6
            assert len(sync.tracker.tracks) == 1
    assert sync.tracker.tracks[0].velocity[0] == pytest.approx(3.0, abs=0.7)


def test_without_prediction_the_map_is_as_before():
    eng = LiveEngine(8, 12, set(), {"A": (0, 7)}, {"A": (11, 7)}, planner=PLANNER)
    sync = MapSync(eng)
    for t, _ in sweep(sync):
        assert not eng.passing and not eng.forecast and len(eng.walls) == 2 and len(eng.dynamic) == 4


def test_a_box_stays_a_wall_while_a_hand_passes_over_it():
    box = [(6, 3), (6, 4)]
    eng = LiveEngine(8, 12, set(), {"A": (0, 7)}, {"A": (11, 7)}, planner=PLANNER)
    sync = MapSync(eng, predict=True)
    n = int((SETTLED_S + 0.2) * 30)
    for i in range(n):
        sync.apply(frame(i / 30 - n / 30, box), i / 30 - n / 30)
    for _ in sweep(sync, box):
        assert set(box) <= eng.walls and not set(box) & eng.passing


def test_a_hand_on_the_rendered_table_is_followed_and_never_driven_into():
    from tests.test_live_app import SPEC, make, run as run_app
    app, vt, clk = make({"A1": (11, 0), "A2": (11, 7)}, {"A1": (11, 7), "A2": (5, 0)}, speeds=(3, 4), predict=True)
    speeds, t0, ticks = [], clk.t, [app.engine.tick_no]

    def sweep_hand():
        vt.set_hand(-60 + (clk.t - t0) * 2.0 * SPEC.cell_mm, SPEC.height_mm / 2)
        eng = app.engine
        speeds.extend(t.velocity[0] for t in app.sync.tracker.tracks if t.moving)
        if eng.tick_no != ticks[-1]:                         # moves started on this very frame's map
            ticks.append(eng.tick_no)
            for r in eng.history[-1].moved:
                x, y = eng.moving[r][2]
                assert app.snapshot.states[y, x] == FREE, (r, (x, y))
    run_app(app, vt, clk, 6.0, sweep_hand)
    assert np.median(speeds) == pytest.approx(2.0, abs=0.5)
    vt.set_hand(None)
    run_app(app, vt, clk, 8.0)
    assert app.engine.arrived and app.engine.watchdog_trips == 0


def test_prediction_can_be_switched_in_both_apps():
    from tests.test_live_app import make
    app = SimApp(Settings(seed=6, person=True))
    assert app.settings.predict
    app.key("f")
    app.step()
    assert not app.settings.predict and not app.engine.forecast and app.engine.dynamic
    live, _, _ = make({"A1": (0, 0)}, {"A1": (5, 5)})
    assert not live.sync.predict and "predict" not in live.modes
    live.set_predict(True)
    assert live.sync.predict and "predict" in live.modes


def test_a_failed_improvement_never_costs_the_plan():
    """With a forecast around, a planner that ran out of time used to make a robot drop its valid plan."""
    solved = []

    def once(grid, agents, lacam):                           # finds the first plan, and nothing after that
        if solved:
            return PlanResult(status="timeout"), None
        solved.append(1)
        return PLANNER(grid, agents, lacam)
    walls = {(5, y) for y in range(4)}
    eng = LiveEngine(6, 12, walls, {"A": (0, 0)}, {"A": (11, 0)}, planner=once, horizon=1)
    for t in range(200):
        eng.set_obstacles([], [(0, 5)], [((0, 5), 0, 20), ((1, 5), 5, 25)])          # somebody far from its route
        if t == 4:
            eng.remove_walls([(5, 0)])                        # a shorter way opens, but nobody finds it in time
        safe_tick(eng)
    assert eng.arrived and eng.plan_version == 1
