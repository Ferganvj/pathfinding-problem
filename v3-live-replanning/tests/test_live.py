"""Tests for the M2b live engine: timing, the dependency-graph executor, the
commit cut and the planner process.

As in M2a, every tick is checked independently of the engine: robots never
share a cell (a moving robot occupies both cells), never stand on or enter a
blocked cell, and only ever arrive in the cell they were moving into, so no
replan can make a robot jump or reverse mid-move.
"""
import os
import random
import sys

import pytest
from hypothesis import HealthCheck, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

import engine.live as live_module
from engine import LiveEngine, deterministic_planner
from engine.executor import build_dependencies
from planner import PlanResult, make_grid, plan
from tests.test_engine import WAIT_TICKS, cbs_solves_now, note_hard_layout
from tests.test_engine import broken_planner

PLANNER = deterministic_planner(2000)


def make_live(rows, cols, density, n, seed, planner=PLANNER, speeds=True, **kw):
    grid = make_grid(rows, cols, density, seed)
    rng = random.Random(seed)
    cells = rng.sample(grid.free_cells(), 2 * n)
    ids = [f"A{i + 1}" for i in range(n)]
    sp = {r: rng.randint(1, 3) for r in ids} if speeds else None
    return LiveEngine(rows, cols, grid.blocked, dict(zip(ids, cells[:n])), dict(zip(ids, cells[n:])),
                      planner=planner, speeds=sp, **kw)


def safe_tick(eng):
    before_pos, before_moving = dict(eng.pos), {r: m[2] for r, m in eng.moving.items()}
    n_moved = len(eng.moved_robots)
    rep = eng.tick()
    picked_up = {r: c for _, r, c in eng.moved_robots[n_moved:]}           # put down elsewhere: a jump is fine
    seen = {}
    for r, cells in eng.occupied().items():
        for c in cells:
            assert c not in eng.blocked, (r, c, rep)
            assert c not in seen, (f"{r} and {seen.get(c)} both in {c}", rep)
            seen[c] = r
        # a robot only ever arrives where it was moving to
        assert eng.pos[r] in (before_pos[r], before_moving.get(r), picked_up.get(r)), (r, before_pos[r], eng.pos[r])
        if r in eng.moving:
            to = eng.moving[r][2]
            assert abs(to[0] - eng.pos[r][0]) + abs(to[1] - eng.pos[r][1]) == 1, (r, eng.pos[r], to)
            if r in rep.moved:                                           # whatever was forecast
                assert to not in eng.passing, (r, "moved into a moving obstacle", to)
            if r in before_moving and eng.pos[r] == before_pos[r]:      # still on the same move
                assert to == before_moving[r], (r, "changed target mid-move")
    return rep


def run_until_arrived(eng, limit=1000):
    for _ in range(limit):
        if eng.arrived:
            return True
        safe_tick(eng)
    return eng.arrived


# --- the dependency graph ----------------------------------------------------------------

def test_following_creates_one_dependency():
    paths = {"A": [(1, 0), (2, 0)], "B": [(0, 0), (1, 0)]}     # B follows A into A's cell
    deps = build_dependencies(paths)
    assert deps[("B", 0)] == {"A": 1} and deps[("A", 0)] == {}


def test_a_fast_robot_waits_behind_a_slow_one():
    eng = LiveEngine(1, 6, set(), {"A": (2, 0), "B": (1, 0)}, {"A": (5, 0), "B": (4, 0)},
                     planner=PLANNER, speeds={"A": 3, "B": 1})
    waited = False
    for _ in range(40):
        rep = safe_tick(eng)
        waited |= "B" in rep.waiting
        if eng.arrived:
            break
    assert eng.arrived and waited and eng.plan_version == 1


@pytest.mark.parametrize("seed", range(10))
def test_mixed_speeds_need_no_replans(seed):
    eng = make_live(10, 14, 0.15, 8, seed)
    assert run_until_arrived(eng)
    assert eng.plan_version == 1 and eng.watchdog_trips == 0


@pytest.mark.parametrize("seed", range(6))
def test_stalls_need_no_replans(seed):
    eng = make_live(10, 14, 0.15, 8, seed)
    rng = random.Random(seed)
    for t in range(1000):
        if t < 40 and rng.random() < 0.3:
            eng.delay(rng.choice(sorted(eng.pos)), rng.randint(1, 8))
        if eng.arrived:
            break
        safe_tick(eng)
    assert eng.arrived and eng.plan_version == 1 and eng.watchdog_trips == 0


# --- replanning with the commit cut ---------------------------------------------------------

@pytest.mark.parametrize("seed", range(8))
def test_walls_across_routes_replan_from_the_cut(seed):
    eng = make_live(14, 22, 0.1, 8, seed, horizon=seed % 3)
    rng = random.Random(seed)
    for _ in range(5):
        safe_tick(eng)
    for t in range(3):
        ahead = sorted({c for r, p in eng.plan_paths.items() for c in p[eng.progress[r] + 2:]})
        eng.add_walls(rng.sample(ahead, min(4, len(ahead))))
        for _ in range(6):
            safe_tick(eng)
    goals = eng.effective_goals()
    for _ in range(1000):
        if not eng.moving and all(eng.pos[r] == goals[r] for r in eng.pos):
            break
        safe_tick(eng)
        goals = eng.effective_goals()
    assert all(eng.pos[r] == goals[r] for r in eng.pos)
    assert eng.watchdog_trips == 0


def test_a_wall_on_a_committed_move_stops_robots_and_replans_from_where_they_are():
    # A1 is slow; the cut would commit its next steps, but the wall lands on them.
    eng = LiveEngine(3, 8, set(), {"A1": (0, 1), "A2": (7, 0)}, {"A1": (7, 1), "A2": (0, 0)},
                     planner=PLANNER, speeds={"A1": 3, "A2": 1}, horizon=3)
    safe_tick(eng)
    eng.add_walls([(2, 1)])
    rep = safe_tick(eng)
    assert rep.status in ("planning", "replanned")
    assert run_until_arrived(eng)
    assert (2, 1) not in [c for p in eng.plan_paths.values() for c in p[1:]]


def test_removing_a_wall_switches_to_a_shorter_route():
    wall = [(2, y) for y in range(6)]
    eng = LiveEngine(7, 5, set(wall), {"A1": (0, 0)}, {"A1": (4, 0)}, planner=PLANNER, speeds={"A1": 2})
    for _ in range(3):
        safe_tick(eng)
    eng.remove_walls(wall)
    assert run_until_arrived(eng)
    assert eng.plan_version == 2


def test_goal_moved_while_running():
    eng = make_live(10, 14, 0.1, 6, 3)
    for _ in range(6):
        safe_tick(eng)
    free = next(c for c in make_grid(10, 14, 0.1, 3).free_cells()
                if c not in eng.goals.values() and c not in eng.pos.values())
    assert eng.set_goal("A1", free)
    assert run_until_arrived(eng) and eng.pos["A1"] == free


# --- broken planners and broken validation -----------------------------------------------

@pytest.mark.parametrize("kind", ["jump", "collide", "swap", "wrong_start", "missing_robot", "through_wall"])
def test_broken_plans_are_rejected(kind):
    eng = LiveEngine(1, 4, {(2, 0)} if kind == "through_wall" else set(),
                     {"A1": (0, 0), "A2": (1, 0)}, {"A1": (1, 0) if kind == "swap" else (3, 0), "A2": (0, 0)},
                     planner=broken_planner(kind))
    for _ in range(5):
        rep = safe_tick(eng)
        assert rep.status == "rejected" and rep.moved == []


def test_the_executor_never_moves_robots_through_a_bad_plan_even_without_validation(monkeypatch):
    monkeypatch.setattr(live_module, "plan_problems", lambda *a, **k: [])
    eng = LiveEngine(2, 2, set(), {"A1": (0, 0), "A2": (1, 0), "A3": (1, 1), "A4": (0, 1)},
                     {"A1": (1, 0), "A2": (1, 1), "A3": (0, 1), "A4": (0, 0)}, planner=broken_planner("jump"))
    for _ in range(100):                                       # a 2x2 rotation: every move waits on the next
        rep = safe_tick(eng)
        assert rep.moved == []


def test_runs_complete_through_lacam_alone():
    lacam_only = lambda grid, agents, lacam: plan(grid, agents, 3600.0, lacam, improve=False, max_nodes=2000)
    for seed in range(4):
        eng = make_live(10, 14, 0.15, 8, seed, planner=lacam_only)
        safe_tick(eng)
        eng.add_walls(sorted({c for p in eng.plan_paths.values() for c in p[3:]} - set(eng.goals.values()))[:3])
        assert run_until_arrived(eng)
        assert {h.planner for h in eng.history if h.planner} == {"LaCAM"}


# --- record and replay ------------------------------------------------------------------

def test_replay_reproduces_a_live_run():
    eng = make_live(14, 22, 0.1, 6, 6)
    for t in range(200):
        if t == 5:
            eng.add_walls([(11, y) for y in range(3, 9)])
        if t == 12:
            eng.delay("A2", 5)
        if t == 20:
            eng.remove_walls([(11, 5)])
        if 25 <= t < 45:
            eng.set_obstacles([(t - 25, 7)])
        if t == 45:
            eng.set_obstacles([])
        if t == 50:
            eng.move_robot("A4", (0, 0))
        safe_tick(eng)
    again = LiveEngine.replay(eng.to_json(), planner=PLANNER, ticks=eng.tick_no)
    assert again.pos == eng.pos and again.moving == eng.moving
    assert [(h.moved, h.status) for h in again.history] == [(h.moved, h.status) for h in eng.history]
    recorded = LiveEngine.replay(eng.to_json(), ticks=eng.tick_no, use_recorded_plans=True)
    assert recorded.pos == eng.pos


class DelayedPlanner:
    """An async planner whose result is ready `delay` polls after the job is submitted."""

    def __init__(self, delay):
        self.delay, self.job, self.left, self.result = delay, None, 0, None

    def submit(self, job_id, grid, agents):
        self.job, self.left = job_id, self.delay
        self.result, _ = PLANNER(grid, agents, None)

    def poll(self, tick):
        if self.job is None:
            return None
        if self.left > 0:
            self.left -= 1
            return None
        job, self.job = self.job, None
        return job, self.result


def corridor_run(cut, delay=4, horizon=6):
    """A1 is slow and its route gets a new wall; A2 is fast, far away, and unaffected.
    The horizon (6 steps) is longer than the planning time (4 ticks)."""
    eng = LiveEngine(4, 10, set(), {"A1": (0, 1), "A2": (0, 3)}, {"A1": (9, 1), "A2": (9, 3)},
                     planner=DelayedPlanner(delay), speeds={"A1": 3, "A2": 1}, horizon=horizon, cut=cut)
    while eng.plan_paths is None:
        safe_tick(eng)
    for _ in range(2):
        safe_tick(eng)
    eng.add_walls([(4, 1)])
    a2_waits, version = 0, eng.plan_version
    while eng.plan_version == version:
        rep = safe_tick(eng)
        a2_waits += "A2" in rep.waiting
    assert run_until_arrived(eng)
    return a2_waits, eng


def test_per_robot_cut_lets_an_unaffected_robot_keep_moving_while_planning():
    shared, _ = corridor_run("shared")                        # A1's shared commit crosses the wall: all drain
    per_robot, eng = corridor_run("per-robot")
    assert shared > 0 and per_robot == 0
    short, _ = corridor_run("per-robot", horizon=2)            # a horizon shorter than planning: A2 waits a bit
    assert 0 < short < shared
    assert (4, 1) not in [c for p in eng.plan_paths.values() for c in p]


def test_per_robot_cut_never_commits_into_a_new_wall():
    _, eng = corridor_run("per-robot", delay=0)
    assert eng.watchdog_trips == 0 and eng.pos["A1"] == (9, 1)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("cut", ["shared", "per-robot"])
def test_walls_across_routes_in_both_cut_modes_with_service(seed, cut):
    eng = make_live(14, 22, 0.1, 8, seed, planner=DelayedPlanner(seed % 3), horizon=seed % 4, cut=cut)
    rng = random.Random(seed)
    for _ in range(5):
        safe_tick(eng)
    for t in range(3):
        if eng.plan_paths:
            ahead = sorted({c for r, p in eng.plan_paths.items() for c in p[eng.progress[r] + 2:]})
            eng.add_walls(rng.sample(ahead, min(4, len(ahead))))
        for _ in range(6):
            safe_tick(eng)
            eng.service()
    for _ in range(1500):
        goals = eng.effective_goals()
        if not eng.moving and all(eng.pos[r] == goals[r] for r in eng.pos):
            break
        safe_tick(eng)
        eng.service()
    assert all(eng.pos[r] == eng.effective_goals()[r] for r in eng.pos)
    assert eng.watchdog_trips == 0


def test_service_uses_a_plan_before_the_next_tick():
    eng = LiveEngine(4, 10, set(), {"A1": (0, 1)}, {"A1": (9, 1)}, planner=DelayedPlanner(0))
    assert eng.service() and eng.plan_version == 0             # submitted without waiting for a tick
    assert eng.service() and eng.plan_version == 1             # collected on the next call (the next frame)
    assert not eng.service()                                   # nothing to do: not recorded
    rep = safe_tick(eng)
    assert rep.replanned and rep.moved == ["A1"]
    ticks_only = LiveEngine(4, 10, set(), {"A1": (0, 1)}, {"A1": (9, 1)}, planner=DelayedPlanner(0))
    assert not safe_tick(ticks_only).moved                     # submit on this tick, collect on the next


def test_cut_mode_can_be_switched_and_is_checked():
    eng = make_live(8, 10, 0.1, 4, 3)
    eng.cut_mode = "per-robot"
    with pytest.raises(ValueError):
        eng.cut_mode = "sometimes"
    assert eng.cut_mode == "per-robot"
    assert [e["kind"] for e in eng.record["events"]] == ["cut_mode"]


def test_replay_reproduces_per_robot_cuts_service_and_mode_switches():
    eng = make_live(14, 22, 0.1, 6, 6, horizon=2, cut="per-robot")
    for t in range(200):
        if t == 5:
            eng.add_walls([(11, y) for y in range(3, 9)])
            eng.service()
        if t == 12:
            eng.delay("A2", 5)
        if t == 20:
            eng.cut_mode = "shared"
            eng.remove_walls([(11, 5)])
        if 25 <= t < 45:
            eng.set_obstacles([(t - 25, 7)])
            eng.service()
        if t == 30:
            eng.cut_mode = "per-robot"
        if t == 45:
            eng.set_obstacles([])
        safe_tick(eng)
    again = LiveEngine.replay(eng.to_json(), planner=PLANNER, ticks=eng.tick_no)
    assert again.pos == eng.pos and again.moving == eng.moving and again.cut_mode == eng.cut_mode
    assert [(h.moved, h.status) for h in again.history] == [(h.moved, h.status) for h in eng.history]


# --- property-based: M2a's random sequences with timing switched on ----------------------

class RandomLiveEvents(RuleBasedStateMachine):
    @initialize(seed=st.integers(0, 10_000), n=st.integers(2, 8), horizon=st.integers(0, 3),
                cut=st.sampled_from(["shared", "per-robot"]))
    def setup(self, seed, n, horizon, cut):
        self.eng = make_live(6, 8, 0.1, n, seed, horizon=horizon, cut=cut)
        self.cells = [(x, y) for x in range(8) for y in range(6)]

    @rule(i=st.integers(0, 47), j=st.integers(0, 47))
    def add_walls(self, i, j):
        self.eng.add_walls([self.cells[i], self.cells[j]])

    @precondition(lambda self: self.eng.blocked)
    @rule(i=st.integers(0, 10_000))
    def remove_wall(self, i):
        walls = sorted(self.eng.blocked)
        self.eng.remove_walls([walls[i % len(walls)]])

    @rule(r=st.integers(0, 7), i=st.integers(0, 47))
    def move_goal(self, r, i):
        robots = sorted(self.eng.pos)
        self.eng.set_goal(robots[r % len(robots)], self.cells[i])

    @rule(r=st.integers(0, 7), ticks=st.integers(1, 6))
    def stall(self, r, ticks):
        robots = sorted(self.eng.pos)
        self.eng.delay(robots[r % len(robots)], ticks)

    @rule(i=st.integers(0, 47), step=st.booleans())
    def person_at(self, i, step):
        """A moving obstacle on one cell, or on two neighbouring cells while it steps."""
        x, y = self.cells[i]
        cells = [(x, y)] + ([(min(x + 1, 7), y)] if step else [])
        self.eng.set_obstacles(cells)

    @rule(i=st.integers(0, 47), dx=st.integers(-1, 1), dy=st.integers(-1, 1), pace=st.integers(1, 6),
          wrong=st.booleans())
    def person_heading_somewhere(self, i, dx, dy, pace, wrong):
        """A moving obstacle with a forecast; `wrong` forecasts have nothing to do with where it is."""
        x, y = self.cells[i]
        windows = [((x + dx * k, y + dy * k), k * pace, (k + 2) * pace) for k in range(6)]
        if wrong:
            windows = [((7 - cx, 5 - cy), a, b + 3) for (cx, cy), a, b in windows]
        self.eng.set_obstacles([], [(x, y)], windows)

    @rule()
    def person_leaves(self):
        self.eng.set_obstacles([])

    @rule(r=st.integers(0, 7), i=st.integers(0, 47))
    def pick_up_robot(self, r, i):
        robots = sorted(self.eng.pos)
        self.eng.move_robot(robots[r % len(robots)], self.cells[i])

    @rule(k=st.integers(1, 8), between=st.booleans())
    def tick(self, k, between):
        for _ in range(k):
            safe_tick(self.eng)
            if between:                            # the eager loop: plan between ticks too
                self.eng.service()

    @rule()
    def service(self):
        self.eng.service()

    @rule()
    def switch_cut_mode(self):
        self.eng.cut_mode = "per-robot" if self.eng.cut_mode == "shared" else "shared"

    @invariant()
    def watchdog_never_trips(self):
        assert self.eng.watchdog_trips == 0

    def teardown(self):
        eng = self.eng
        eng.set_obstacles([])
        waiting = 0
        for _ in range(600):
            goals = eng.effective_goals()
            if not eng.moving and all(eng.pos[r] == goals[r] for r in eng.pos):
                return
            rep = safe_tick(eng)
            if rep.status == "no plan":
                return
            waiting = waiting + 1 if rep.status == "planning" and not eng.moving else 0
            if waiting >= WAIT_TICKS:              # a hard layout: see test_engine.py
                assert not cbs_solves_now(eng), f"CBS solves this but the engine waits: {eng.to_json()}"
                note_hard_layout(eng, RandomLiveEvents.TestCase.settings.max_examples)
                return
        last = eng.history[-1]
        raise AssertionError(f"robots did not arrive: {eng.pos} -> {eng.effective_goals()}; "
                             f"last step: {last.status} {last.message!r}; record: {eng.to_json()}")


RandomLiveEvents.TestCase.settings = settings(max_examples=100 if os.environ.get("V3_QUICK") else 1000,
                                              stateful_step_count=25, deadline=None, derandomize=True,
                                              suppress_health_check=[HealthCheck.too_slow])
test_random_live_events = RandomLiveEvents.TestCase


# --- the planner process ------------------------------------------------------------------

@pytest.fixture(scope="module")
def worker():
    from engine.worker import PlannerWorker
    w = PlannerWorker(budget_s=0.2, max_nodes=2000)
    assert w.wait_ready()
    yield w
    w.close()


def test_worker_returns_the_same_plan_as_in_process(worker):
    import time
    from tests.test_lacam import random_instance
    grid, agents = random_instance(10, 14, 0.15, 6, 2)
    worker.submit(1, grid, agents)
    end = time.monotonic() + 10
    got = None
    while got is None and time.monotonic() < end:
        got = worker.poll()
        time.sleep(0.005)
    here, _ = plan(grid, agents, 0.2, max_nodes=2000)
    assert got is not None and got[0] == 1
    assert got[1].paths == here.paths and got[1].planner == here.planner


def drive(eng, worker, events, limit_s=20.0):
    import time
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if eng.tick_no in events:
            events[eng.tick_no](eng)
        safe_tick(eng)
        if eng.arrived and eng.tick_no > max(events, default=0):
            return True
        time.sleep(0.002)
    return False


def test_live_engine_with_the_worker(worker):
    for seed in range(3):
        eng = make_live(14, 22, 0.12, 8, seed, planner=worker, horizon=1)
        events = {30: lambda e: e.add_walls([(11, y) for y in range(4, 9)]), 45: lambda e: e.delay("A3", 8)}
        assert drive(eng, worker, events)
        assert eng.watchdog_trips == 0
        again = LiveEngine.replay(eng.to_json(), ticks=eng.tick_no, use_recorded_plans=True)
        assert again.pos == eng.pos


def test_a_dead_worker_is_restarted(worker):
    eng = make_live(10, 14, 0.1, 6, 5, planner=worker)
    def kill(e):
        worker.proc.kill()
        worker.proc.join()
    assert drive(eng, worker, {0: kill})
    assert eng.worker_restarts >= 1 and worker.wait_ready()
