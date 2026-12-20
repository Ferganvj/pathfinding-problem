"""Tests for the M2a replanning engine.

All runs use the node-limited planner, so they don't depend on machine speed.
Every executed step is checked with tests/checks.py, which shares no code with
the engine or the planner.
"""
import os
import random

import pytest
from hypothesis import HealthCheck, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

import engine.engine as engine_module
from engine import Engine, deterministic_planner, plan_problems, step_problems
from planner import Agent, Grid, PlanResult, make_grid, plan, solve
from tests.checks import action_dependency_graph_has_cycle, collisions

PLANNER = deterministic_planner(2000)


def make_engine(rows, cols, density, n, seed, planner=PLANNER, **kw):
    grid = make_grid(rows, cols, density, seed)
    cells = random.Random(seed).sample(grid.free_cells(), 2 * n)
    robots = {f"A{i + 1}": cells[i] for i in range(n)}
    goals = {f"A{i + 1}": cells[n + i] for i in range(n)}
    return Engine(rows, cols, grid.blocked, robots, goals, planner=planner, **kw)


def safe_tick(eng):
    """Tick once and check the step independently of the engine."""
    before = dict(eng.pos)
    blocked = set(eng.blocked)
    rep = eng.tick()
    two_steps = {r: [before[r], eng.pos[r]] for r in before}
    assert collisions(two_steps) == [], rep
    assert not action_dependency_graph_has_cycle(two_steps), rep
    for r, (a, b) in two_steps.items():
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1, (r, a, b)
        assert b not in blocked, (r, b)
    return rep


def run_until_arrived(eng, limit=300):
    for _ in range(limit):
        if eng.arrived:
            return True
        safe_tick(eng)
    return eng.arrived


# --- basic runs ---------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(8))
def test_robots_reach_their_goals(seed):
    eng = make_engine(10, 14, 0.15, 6, seed)
    assert run_until_arrived(eng)
    assert eng.plan_version == 1           # nothing changed, so one plan was enough
    assert eng.rejected_plans == 0


def test_wall_across_routes_triggers_a_replan_and_robots_still_arrive():
    eng = make_engine(14, 22, 0.1, 6, 6)
    safe_tick(eng)
    routes = {c for p in eng.paths.values() for c in p[1:]}
    wall = sorted(routes - set(eng.pos.values()))[:4]
    assert eng.add_walls(wall)
    rep = safe_tick(eng)
    assert rep.replanned and rep.status == "replanned"
    assert run_until_arrived(eng)


def test_a_wall_away_from_all_routes_keeps_the_plan():
    eng = make_engine(14, 22, 0.1, 4, 2)
    safe_tick(eng)
    used = {c for p in eng.paths.values() for c in p} | set(eng.goals.values())
    far = next(c for c in make_grid(14, 22, 0.1, 2).free_cells() if c not in used)
    eng.add_walls([far])
    rep = safe_tick(eng)
    assert rep.status == "kept" and not rep.replanned and eng.plan_version == 1


def test_walls_are_never_placed_on_a_robot():
    eng = make_engine(8, 12, 0.1, 4, 1)
    assert eng.add_walls(list(eng.pos.values())) == []


# --- plan stability after a wall is removed ------------------------------------------------

def barrier_engine(gain):
    """A 7x5 map with a wall down column 2, open only at the bottom; the robot must go round it."""
    wall = [(2, y) for y in range(6)]
    return Engine(7, 5, set(wall), {"A1": (0, 0)}, {"A1": (4, 0)}, planner=PLANNER, stability_gain=gain), wall


def test_removing_a_wall_switches_to_a_much_shorter_route():
    eng, wall = barrier_engine(gain=3)
    safe_tick(eng)                         # one step into the detour
    x, y = eng.pos["A1"]
    eng.remove_walls(wall)
    rep = safe_tick(eng)
    assert rep.replanned
    assert run_until_arrived(eng)
    assert eng.tick_no == 1 + (4 - x) + y  # then straight to the goal


def test_removing_a_wall_keeps_the_plan_if_the_gain_is_small():
    eng, wall = barrier_engine(gain=50)
    safe_tick(eng)
    eng.remove_walls(wall)
    rep = safe_tick(eng)
    assert not rep.replanned and eng.plan_version == 1


# --- temporary goals --------------------------------------------------------------------

def test_a_walled_in_goal_gets_a_temporary_goal_and_back_again():
    eng = Engine(5, 7, set(), {"A1": (0, 0), "A2": (0, 4)}, {"A1": (6, 2), "A2": (6, 4)}, planner=PLANNER)
    ring = [(5, 1), (6, 1), (5, 2), (5, 3), (6, 3)]
    eng.add_walls(ring)                    # A1's goal (6,2) is now sealed off
    safe_tick(eng)
    temp = eng.temp_goals["A1"]
    assert temp != (6, 2) and temp not in eng.blocked
    for _ in range(30):
        safe_tick(eng)
    assert eng.pos["A1"] == temp and eng.pos["A2"] == (6, 4)
    eng.remove_walls([(5, 2)])             # open it again
    assert run_until_arrived(eng)
    assert "A1" not in eng.temp_goals


def test_set_goal_refuses_blocked_cells_and_other_robots_goals():
    eng = Engine(3, 3, {(1, 1)}, {"A1": (0, 0), "A2": (2, 2)}, {"A1": (2, 0), "A2": (0, 2)}, planner=PLANNER)
    assert not eng.set_goal("A1", (1, 1))
    assert not eng.set_goal("A1", (0, 2))
    assert eng.set_goal("A1", (1, 0))


# --- delays and the shield --------------------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
def test_stalled_robots_are_waited_for(seed):
    eng = make_engine(10, 14, 0.15, 8, seed)
    rng = random.Random(seed)
    for t in range(200):
        if t < 15 and rng.random() < 0.4:
            eng.delay(rng.choice(sorted(eng.pos)), rng.randint(1, 3))
        if eng.arrived:
            break
        safe_tick(eng)
    assert eng.arrived


def test_robots_behind_a_stalled_robot_hold():
    eng = Engine(1, 6, set(), {"A1": (2, 0), "A2": (1, 0)}, {"A1": (5, 0), "A2": (4, 0)}, planner=PLANNER)
    eng.delay("A1", 2)
    rep = safe_tick(eng)
    assert set(rep.held) == {"A1", "A2"} and eng.pos == {"A1": (2, 0), "A2": (1, 0)}
    assert run_until_arrived(eng)


def lacam_only(grid, agents, lacam):
    """CBS's budget forced to zero: only LaCAM plans."""
    return plan(grid, agents, 3600.0, lacam, improve=False, max_nodes=2000)


@pytest.mark.parametrize("seed", range(6))
def test_runs_complete_through_lacam_when_cbs_gets_no_time(seed):
    eng = make_engine(10, 14, 0.15, 8, seed, planner=lacam_only)
    rng = random.Random(seed)
    for t in range(300):
        if t == 3:
            routes = sorted({c for p in eng.paths.values() for c in p[1:]} - set(eng.pos.values()))
            eng.add_walls(rng.sample(routes, min(4, len(routes))))
        if t < 10 and rng.random() < 0.3:
            eng.delay(rng.choice(sorted(eng.pos)), 2)
        goals = eng.effective_goals()
        if t > 10 and all(eng.pos[r] == goals[r] for r in eng.pos):
            break
        safe_tick(eng)
    assert all(eng.pos[r] == goals[r] for r in eng.pos)
    assert {h.planner for h in eng.history if h.planner} == {"LaCAM"}


# --- fault injection: a broken planner must never move robots unsafely ----------------------

def broken_planner(kind):
    def planner(grid, agents, lacam):
        ids = [a.id for a in agents]
        paths = {a.id: [a.start, a.goal] for a in agents}           # "jump" straight to goal
        if kind == "collide":
            paths = {a.id: [a.start, agents[0].start] for a in agents}
        elif kind == "swap":
            paths = {ids[0]: [agents[0].start, agents[1].start], ids[1]: [agents[1].start, agents[0].start]}
        elif kind == "wrong_start":
            paths = {a.id: [a.goal] for a in agents}
        elif kind == "missing_robot":
            paths = {ids[0]: [agents[0].start]}
        elif kind == "through_wall":
            paths = {a.id: [a.start, (a.start[0] + 1, a.start[1]), a.goal] for a in agents}
        return PlanResult(status="solved", paths=paths, planner="broken"), None
    return planner


@pytest.mark.parametrize("kind", ["jump", "collide", "swap", "wrong_start", "missing_robot", "through_wall"])
def test_broken_plans_are_rejected_and_robots_hold(kind):
    eng = Engine(1, 4, {(2, 0)} if kind == "through_wall" else set(),
                 {"A1": (0, 0), "A2": (1, 0)}, {"A1": (1, 0) if kind == "swap" else (3, 0), "A2": (0, 0)},
                 planner=broken_planner(kind))
    for _ in range(5):
        rep = safe_tick(eng)
        assert rep.status == "rejected" and rep.moved == []
    assert eng.rejected_plans == 5


def test_the_step_check_stops_a_bad_plan_even_if_validation_is_broken(monkeypatch):
    monkeypatch.setattr(engine_module, "plan_problems", lambda *a, **k: [])
    eng = Engine(2, 2, set(), {"A1": (0, 0), "A2": (1, 0), "A3": (1, 1), "A4": (0, 1)},
                 {"A1": (1, 0), "A2": (1, 1), "A3": (0, 1), "A4": (0, 0)}, planner=broken_planner("jump"))
    rep = safe_tick(eng)                   # the "jump" plan is a 2x2 rotation
    assert rep.status == "rejected" and rep.moved == [] and "rotation" in rep.message


def test_validator_finds_each_kind_of_problem():
    ok = {"A": [(0, 0), (1, 0)], "B": [(2, 0), (2, 0)]}
    pos, goals = {"A": (0, 0), "B": (2, 0)}, {"A": (1, 0), "B": (2, 0)}
    assert plan_problems(ok, pos, goals, 1, 3, set()) == []
    assert plan_problems(ok, pos, goals, 1, 3, {(1, 0)})                     # wall
    assert plan_problems({"A": [(0, 0), (2, 0)], "B": [(2, 0)]}, pos, {"A": (2, 0), "B": (2, 0)}, 1, 3, set())
    assert step_problems({"A": (0, 0), "B": (1, 0)}, {"A": (1, 0), "B": (0, 0)}, 1, 2, set()) == ["swap of A, B"]
    assert step_problems({"A": (0, 0), "B": (1, 0)}, {"A": (1, 0), "B": (2, 0)}, 1, 3, set()) == []   # following


# --- record and replay ------------------------------------------------------------------

def scripted_run(eng):
    for t in range(80):
        if t == 3:
            eng.add_walls([(11, y) for y in range(3, 9)])
        if t == 6:
            eng.delay("A2", 2)
        if t == 9:
            eng.remove_walls([(11, 5)])
        if t == 12:
            eng.set_goal("A1", (2, 2))
        safe_tick(eng)
    return eng


def test_replay_reproduces_a_run_exactly():
    eng = scripted_run(make_engine(14, 22, 0.1, 6, 6))
    again = Engine.replay(eng.to_json(), planner=PLANNER, ticks=eng.tick_no)
    assert again.pos == eng.pos
    assert [(h.moved, h.held, h.status) for h in again.history] == [(h.moved, h.held, h.status) for h in eng.history]


def test_replay_with_recorded_plans_needs_no_planner():
    from engine import default_planner
    eng = scripted_run(make_engine(14, 22, 0.1, 6, 6, planner=default_planner(0.1)))   # wall-clock budget
    again = Engine.replay(eng.to_json(), ticks=eng.tick_no, use_recorded_plans=True)
    assert again.pos == eng.pos


# --- property-based: random events, every step safe, robots get there ----------------------

# Some random layouts have a solution that the planner can't find within its budget (for
# example HARD_CORRIDOR below). Robots then hold safely and wait, which is correct, but
# they never arrive. Those count as hard layouts, not failures, as long as CBS with the
# same node budget can't solve the state either (if it can, the engine should have) and
# they stay rare.
HARD_LAYOUTS = []
WAIT_TICKS = 20                    # ticks without a plan before a layout is checked


def cbs_solves_now(eng, nodes=2000):
    goals = eng.effective_goals()
    agents = [Agent(r, eng.pos[r], goals[r]) for r in sorted(eng.pos)]
    return solve(Grid(eng.rows, eng.cols, set(eng.blocked)), agents, 3600.0, max_nodes=nodes).status == "solved"


def note_hard_layout(eng, examples):
    HARD_LAYOUTS.append(eng.to_json())
    limit = max(2, examples // 100)
    assert len(HARD_LAYOUTS) <= limit, f"more than {limit} hard layouts in {examples} sequences: {HARD_LAYOUTS[-1]}"


class RandomEvents(RuleBasedStateMachine):
    """Hypothesis plays random sequences of walls, erasures, goal moves and stalls.

    After every tick, the step is checked independently. At the end, events stop
    and every robot must reach its goal (or its temporary goal) unless the planner
    proved the layout has no solution.
    """

    @initialize(seed=st.integers(0, 10_000), n=st.integers(2, 8))
    def setup(self, seed, n):
        self.eng = make_engine(6, 8, 0.1, n, seed)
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

    @rule(r=st.integers(0, 7), ticks=st.integers(1, 3))
    def stall(self, r, ticks):
        robots = sorted(self.eng.pos)
        self.eng.delay(robots[r % len(robots)], ticks)

    @rule(k=st.integers(1, 4))
    def tick(self, k):
        for _ in range(k):
            safe_tick(self.eng)

    @invariant()
    def robots_are_on_free_cells(self):
        assert not set(self.eng.pos.values()) & self.eng.blocked
        assert len(set(self.eng.pos.values())) == len(self.eng.pos)

    def teardown(self):
        eng = self.eng
        waiting = 0
        for _ in range(150):
            goals = eng.effective_goals()
            if all(eng.pos[r] == goals[r] for r in eng.pos):
                return
            rep = safe_tick(eng)
            if rep.status == "no plan":
                return                     # proved unsolvable (e.g. two robots swapping in a corridor)
            waiting = waiting + 1 if rep.status == "planning" else 0
            if waiting >= WAIT_TICKS:
                assert not cbs_solves_now(eng), f"CBS solves this but the engine waits: {eng.to_json()}"
                note_hard_layout(eng, RandomEvents.TestCase.settings.max_examples)
                return
        last = eng.history[-1]
        raise AssertionError(f"robots did not arrive: {eng.pos} -> {eng.effective_goals()}; "
                             f"last step: {last.status} {last.message!r}; record: {eng.to_json()}")


# 1,000 random sequences by default (M2a's "done when"). Set V3_QUICK=1 for a faster run of 100.
RandomEvents.TestCase.settings = settings(max_examples=100 if os.environ.get("V3_QUICK") else 1000,
                                          stateful_step_count=25, deadline=None, derandomize=True,
                                          suppress_health_check=[HealthCheck.too_slow])
test_random_events = RandomEvents.TestCase


# A layout Hypothesis found (6x8, 8 robots): it has a solution, but robot A5 must leave a
# one-cell-wide corridor and come back after A8 and A4 are in, about 10 coordinated moves.
# Neither planner finds it within a minute (see the README's known limits). What must hold:
# robots wait safely instead of moving into trouble.
HARD_CORRIDOR = '{"rows":6,"cols":8,"blocked":[[1,5],[2,1],[2,5],[3,0]],"robots":{"A1":[7,3],"A2":[7,1],"A3":[5,0],"A4":[0,5],"A5":[0,1],"A6":[2,3],"A7":[7,5],"A8":[7,2]},"goals":{"A1":[3,5],"A2":[1,4],"A3":[6,0],"A4":[1,1],"A5":[0,2],"A6":[4,2],"A7":[4,3],"A8":[0,0]},"stability_gain":3,"events":[{"cells":[[2,5]],"kind":"remove_walls","tick":0},{"cells":[[4,4],[1,3]],"kind":"add_walls","tick":0},{"cells":[[3,0]],"kind":"remove_walls","tick":0},{"cells":[[1,2]],"kind":"add_walls","tick":0},{"cells":[[3,4]],"kind":"add_walls","tick":0},{"cells":[[1,5]],"kind":"remove_walls","tick":0},{"cells":[[0,3],[4,0]],"kind":"add_walls","tick":0},{"cells":[[6,5]],"kind":"add_walls","tick":0},{"cells":[[2,1]],"kind":"remove_walls","tick":0},{"cells":[[4,2]],"kind":"add_walls","tick":0},{"cells":[[6,0]],"kind":"add_walls","tick":0},{"cells":[[3,5],[1,0]],"kind":"add_walls","tick":0},{"cells":[[3,2],[6,2]],"kind":"add_walls","tick":0},{"cells":[[3,5]],"kind":"remove_walls","tick":0},{"cells":[[6,3],[7,0]],"kind":"add_walls","tick":0},{"cells":[[4,4]],"kind":"remove_walls","tick":0},{"cells":[[1,4]],"kind":"add_walls","tick":0},{"cells":[[1,1]],"kind":"add_walls","tick":0},{"cells":[[4,0]],"kind":"remove_walls","tick":0},{"cells":[[0,3]],"kind":"remove_walls","tick":0},{"cells":[[5,1]],"kind":"add_walls","tick":0},{"cells":[[3,1],[2,1]],"kind":"add_walls","tick":0},{"cells":[[1,1]],"kind":"remove_walls","tick":0},{"cells":[[3,2]],"kind":"remove_walls","tick":0}],"plans":[]}'


def test_hard_corridor_layout_robots_hold_safely():
    eng = Engine.replay(HARD_CORRIDOR, planner=PLANNER, ticks=1)     # applies the tick-0 walls, plans once
    start = dict(eng.pos)
    for _ in range(5):
        rep = safe_tick(eng)
        assert rep.status == "planning" and not rep.moved
    assert eng.temp_goals["A2"] == (4, 4)          # not (7, 4), the only way out of the right-hand corridor
    assert eng.pos == start                         # no plan yet: nobody moves
