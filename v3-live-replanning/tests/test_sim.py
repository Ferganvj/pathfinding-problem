"""Tests for the M3 simulator, run headless (no window).

The app is driven with the same calls the window makes (press, motion, release,
key, update), and every engine tick is checked: robots never share a cell, never
stand on or enter a wall or the person's cells, and only arrive where they were
heading.
"""
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame
import pytest

from sim.app import Settings, SimApp
from sim.draw import Renderer
from sim.person import ScriptedPerson


@pytest.fixture(scope="module", autouse=True)
def display():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield
    pygame.quit()


def checked_steps(app, n):
    """Run `n` engine ticks through the app, checking each one."""
    for _ in range(n):
        eng = app.engine
        before_pos, before_moving = dict(eng.pos), {r: m[2] for r, m in eng.moving.items()}
        n_moved = len(eng.moved_robots)
        app.step()
        picked_up = {r: c for _, r, c in eng.moved_robots[n_moved:]}      # put down by the user: a jump is fine
        person = app.person.cells() if app.person else set()
        seen = {}
        for r, cells in eng.occupied().items():
            for c in cells:
                assert c not in eng.walls, (r, c)
                assert c not in person, (r, "in the person's cell", c)
                assert c not in seen, (r, seen.get(c), c)
                seen[c] = r
            assert eng.pos[r] in (before_pos[r], before_moving.get(r), picked_up.get(r)), (r, before_pos[r], eng.pos[r])
        assert eng.watchdog_trips == 0


def run_until_arrived(app, limit=1500):
    for _ in range(limit):
        if app.engine.arrived:
            return True
        checked_steps(app, 1)
    return app.engine.arrived


def drag(app, cells, button=1):
    app.press(cells[0], button)
    for c in cells[1:]:
        app.motion(c)
    app.release(cells[-1])


def test_robots_arrive_without_input():
    app = SimApp(Settings(seed=6))
    assert run_until_arrived(app)
    assert app.engine.plan_version == 1
    assert app.log[-1].text == "All robots arrived"


def test_drawing_a_wall_across_routes_makes_robots_reroute():
    app = SimApp(Settings(seed=6))
    checked_steps(app, 8)
    route = app.route_ahead("A1")
    blocked_cell = next(c for c in route[2:] if c not in app.engine.goals.values())
    x, y = blocked_cell
    line = [(x, yy) for yy in range(max(0, y - 2), min(app.settings.rows, y + 3))]
    drag(app, line)
    assert blocked_cell in app.engine.walls
    checked_steps(app, 3)
    assert app.engine.plan_version >= 2
    assert any(l.text.startswith("Replanned") for l in app.log)
    assert run_until_arrived(app)


def test_right_drag_erases_walls():
    app = SimApp(Settings(seed=6))
    wall = sorted(app.engine.walls)[:3]
    drag(app, wall, button=3)
    assert not set(wall) & app.engine.walls
    checked_steps(app, 1)
    assert any(l.text == "Wall erased" for l in app.log)


def test_dragging_a_goal_moves_it():
    app = SimApp(Settings(seed=6))
    checked_steps(app, 2)
    goal = app.engine.goals["A2"]
    free = next((x, y) for x in range(app.settings.cols) for y in range(app.settings.rows)
                        if (x, y) not in app.engine.walls and (x, y) not in app.engine.goals.values()
                        and (x, y) not in app.engine.pos.values())
    drag(app, [goal, free])
    assert app.engine.goals["A2"] == free
    assert run_until_arrived(app)
    assert app.engine.pos["A2"] == free


def free_cell(app):
    eng = app.engine
    return next((x, y) for x in range(app.settings.cols) for y in range(app.settings.rows)
                if (x, y) not in eng.walls and (x, y) not in eng.pos.values()
                and all((x, y) != m[2] for m in eng.moving.values()) and (x, y) not in eng.goals.values())


def test_dragging_a_robot_moves_it_and_robots_plan_again():
    app = SimApp(Settings(seed=6))
    checked_steps(app, 3)
    eng = app.engine
    target = free_cell(app)
    was_moving = "A3" in eng.moving
    drag(app, [eng.pos["A3"], target])
    if was_moving:                              # applied once its current step is done
        assert eng.pos["A3"] != target and "finishes" in app.notice
        checked_steps(app, eng.speeds["A3"])
    assert eng.pos["A3"] == target
    assert any(l.text == "Robot moved · A3" for l in app.log)
    assert run_until_arrived(app)


def test_a_robot_cannot_be_put_on_a_wall():
    app = SimApp(Settings(seed=6))
    wall = sorted(app.engine.walls)[0]
    drag(app, [app.engine.pos["A1"], wall])
    checked_steps(app, 5)
    assert app.engine.pos["A1"] != wall and "wall" in app.notice


def test_walls_are_not_drawn_on_robots_or_the_person():
    app = SimApp(Settings(seed=6, person=True))
    checked_steps(app, 2)
    cells = list(app.engine.pos.values()) + sorted(app.person.cells())
    for c in cells:
        app._draw(c)
    assert not set(cells) & app.engine.walls


def test_the_person_walks_both_ways_and_robots_keep_clear():
    app = SimApp(Settings(seed=6, person=True, person_step_ticks=2))
    ends = set(app.person.ends)
    visited = set()
    for _ in range(400):
        checked_steps(app, 1)
        visited.add(app.person.cell)
    assert ends <= visited                  # walked to both ends
    for _ in range(1500):                   # after the person leaves, everyone still gets there
        if app.engine.arrived:
            break
        if app.person:
            app.toggle_person()
        checked_steps(app, 1)
    assert app.engine.arrived


def test_person_waits_for_a_robot_in_a_corridor():
    p = ScriptedPerson(1, 5, ((0, 0), (4, 0)), step_ticks=1)
    p.tick(set(), lambda c: c == (1, 0), {(1, 0)})
    assert p.cell == (0, 0) and p.next is None
    p.tick(set(), lambda c: False)
    assert p.next == (1, 0)


def test_person_walks_around_a_parked_robot():
    p = ScriptedPerson(3, 5, ((0, 1), (4, 1)), step_ticks=1)
    robot = {(2, 1)}
    for _ in range(12):
        p.tick(set(), lambda c: c in robot, robot)
        assert p.cell not in robot and p.next not in robot
    assert p.cell == (4, 1) or p.target == 0     # got past it


def test_pause_and_step():
    app = SimApp(Settings(seed=6))
    app.key("space")
    assert app.update(1.0) == 0 and app.engine.tick_no == 0
    app.key("s")
    assert app.engine.tick_no == 1
    app.key("space")
    assert app.update(0.25) == 2


def test_restart_and_new_layout():
    app = SimApp(Settings(seed=6))
    checked_steps(app, 5)
    app.key("n")
    assert app.settings.seed == 7 and app.engine.tick_no == 0
    app.key("r")
    assert app.settings.seed == 7 and app.engine.tick_no == 0


def test_renderer_draws_every_state_and_maps_clicks_to_cells():
    app = SimApp(Settings(seed=6, person=True))
    r = Renderer(app)
    assert r.cell_at(r.gx + 5, r.gy + 5) == (0, 0)
    assert r.cell_at(r.gx + r.cell * 3 + 1, r.gy + r.cell * 2 + 1) == (3, 2)
    assert r.cell_at(r.gx - 5, r.gy) is None
    checked_steps(app, 3)
    drag(app, [(11, y) for y in range(3, 9)])
    app.hover = (2, 2)
    for _ in range(30):
        app.update(1 / 30)
        frame = r.frame()
    assert frame.get_size() == (1280, 780)
    big = Renderer(app, scale=2).frame(cursor=(2, 2))
    assert big.get_size() == (1280, 780)


def test_frames_stay_fast_while_the_worker_plans():
    """M3's 'done when': the frame rate holds while the planner works at full CPU."""
    from engine.worker import PlannerWorker
    with PlannerWorker(budget_s=0.25) as w:
        assert w.wait_ready()
        app = SimApp(Settings(robots=14, density=0.25, seed=3, person=True, budget_s=0.25), planner=w)
        r = Renderer(app)
        times, busy = [], 0
        for n in range(240):
            if n % 60 == 30 and app.engine.plan_paths:
                for c in app.engine.plan_paths[app.ids[n % len(app.ids)]][2:6]:
                    app.press(c, 1)
                    app.release(c)
            t0 = time.perf_counter()
            app.update(1 / 60)
            r.frame()
            times.append(time.perf_counter() - t0)
            busy += w.busy
            time.sleep(max(0.0, 1 / 60 - times[-1]))
        times.sort()
        assert busy > 60                                   # the worker really was planning
        # On the laptop this was written on, 95 % of frames take under 5 ms. The limits leave
        # room for slower or busier machines; planning in this process would take 100 ms and more.
        assert times[int(0.95 * len(times))] < 0.04
        assert times[-1] < 0.15
