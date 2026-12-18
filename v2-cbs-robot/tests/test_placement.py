"""Tests for connected maps, placement rules, the pre-solve check and click mapping."""
import random
import time

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbs_sim.api import SimulatorAPI
from cbs_sim.grid import free_regions, make_grid
from cbs_sim.render import cell_at_pixel, draw_scene
from cbs_sim.types import Cell


@pytest.mark.parametrize("density", [0.0, 0.16, 0.25, 0.35])
def test_generated_maps_have_no_sealed_pockets(density):
    for seed in range(60):
        rng = random.Random(seed)
        g = make_grid(rng.randint(8, 28), rng.randint(10, 36), density, seed)
        assert len(free_regions(g)) == 1


def test_random_agents_always_have_reachable_goals():
    for seed in range(100):
        random.seed(seed)
        api = SimulatorAPI()
        api.request("PUT", "/config", {"obstacle_density": 0.35})
        api.request("POST", "/grid")
        assert api._precheck() is None


def test_placing_on_a_wall_removes_it():
    api = SimulatorAPI()
    wall = next(iter(api.grid.obstacles))
    x, y = map(int, wall.split(","))
    res = api.request("PUT", f"/agents/{api.agents[0].id}", {"goal": Cell(x, y)})
    assert res.status == 200
    assert wall not in api.grid.obstacles
    assert len(free_regions(api.grid)) == 1


def test_placing_on_another_robots_cell_is_refused():
    api = SimulatorAPI()
    a, b = api.agents[0], api.agents[1]
    res = api.request("PUT", f"/agents/{a.id}", {"goal": b.goal})
    assert res.status == 400
    assert b.id in res.data["error"]


def test_placing_outside_the_grid_is_refused():
    api = SimulatorAPI()
    res = api.request("PUT", f"/agents/{api.agents[0].id}", {"start": Cell(-1, 0)})
    assert res.status == 400


def test_walled_off_goal_is_refused_fast_with_a_clear_message():
    api = SimulatorAPI()
    a = api.agents[0]
    gx, gy = a.goal.x, a.goal.y
    for nx, ny in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
        if (nx, ny) != (a.start.x, a.start.y):
            api.grid.obstacles.add(f"{nx},{ny}")
    t0 = time.perf_counter()
    api.request("POST", "/plan")
    assert (time.perf_counter() - t0) < 0.5
    assert api.solution is None
    assert a.id in api.plan_error and "reached" in api.plan_error


def test_shared_start_is_refused_by_precheck():
    api = SimulatorAPI()
    api.agents[1].start = api.agents[0].start  # bypass placement rules on purpose
    api.request("POST", "/plan")
    assert api.solution is None
    assert "share the same start" in api.plan_error


def test_click_pixel_maps_to_the_right_cell():
    api = SimulatorAPI()
    fig = draw_scene(api)
    ax = fig.axes[0]
    height = fig.canvas.get_width_height()[1]
    for x, y in [(0, 0), (5, 3), (api.grid.cols - 1, api.grid.rows - 1)]:
        for dx, dy in [(0, 0), (0.4, -0.4)]:  # cell centre and near a corner
            px, py = ax.transData.transform((x + dx, y + dy))
            assert cell_at_pixel(fig, px, height - py, api.grid.rows, api.grid.cols) == (x, y)
    # A click on the legend, below the grid, maps to no cell.
    assert cell_at_pixel(fig, 20, height - 5, api.grid.rows, api.grid.cols) is None
    plt.close(fig)
