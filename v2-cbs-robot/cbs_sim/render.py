"""Draw the simulator grid in the "facility floor plan" style.

Shared by the Streamlit app and scripts/record_demo.py so both look the same.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

INK = "#1f2328"
SUB = "#59636e"
GRID = "#e9ecef"
BORDER = "#c9ced4"
WALL = "#f3f4f6"
WALL_EDGE = "#8c949e"
HATCH = "#bcc2c9"
KEY_GRAY = "#59636e"


def _pos(path, t: float):
    """Position along a path at (possibly fractional) time t."""
    if not path:
        return None
    i = int(t)
    a = path[min(i, len(path) - 1)]
    b = path[min(i + 1, len(path) - 1)]
    f = t - i
    return a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f


def draw_scene(api, t: float | None = None, legend: bool = True, figsize=(9.2, 7.6), dpi=110):
    """Return a matplotlib figure of the grid, routes and agents at time t (default: current tick)."""
    t = api.tick if t is None else t
    plt.rcParams.update({"hatch.color": HATCH, "hatch.linewidth": 0.7})
    rows, cols = api.grid.rows, api.grid.cols
    agents = api.agents
    robot_rows = (len(agents) + 7) // 8 if legend and agents else 0
    legend_h = (0.09 + 0.055 * robot_rows) if legend else 0.0

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="white")
    ax = fig.add_axes([0.01, 0.01 + legend_h, 0.98, 0.98 - legend_h])
    ax.set_facecolor("white")

    for x in range(cols + 1):
        ax.plot([x - .5, x - .5], [-.5, rows - .5], color=GRID, lw=0.7, zorder=1)
    for y in range(rows + 1):
        ax.plot([-.5, cols - .5], [y - .5, y - .5], color=GRID, lw=0.7, zorder=1)
    ax.add_patch(Rectangle((-.5, -.5), cols, rows, fill=False, ec=BORDER, lw=1, zorder=1))

    for k in api.grid.obstacles:
        sx, sy = map(int, k.split(","))
        ax.add_patch(Rectangle((sx - .5, sy - .5), 1, 1, fc=WALL, ec=WALL_EDGE,
                               hatch="////", lw=0.8, zorder=2))

    sol = api.solution or {}
    for a in agents:
        c = a.color
        p = sol.get(a.id)
        if p and len(p) > 1:
            cut = min(int(t), len(p) - 1)
            here = _pos(p, t)
            done = [(q.x, q.y) for q in p[: cut + 1]] + [here]
            ahead = [here] + [(q.x, q.y) for q in p[cut + 1:]]
            for pts, alpha in ((done, 0.3), (ahead, 1.0)):
                ax.plot([q[0] for q in pts], [q[1] for q in pts], color=c, lw=2.2, alpha=alpha,
                        solid_capstyle="round", solid_joinstyle="round", zorder=4)
        ax.add_patch(Circle((a.start.x, a.start.y), 0.17, fc="white", ec=c, lw=1.8, zorder=5))
        ax.add_patch(Rectangle((a.goal.x - .32, a.goal.y - .32), .64, .64,
                               fc=to_rgba(c, .15), ec=c, lw=1.8, zorder=5))

    for a in agents:
        p = sol.get(a.id)
        x, y = _pos(p, t) if p else (a.start.x, a.start.y)
        ax.add_patch(Circle((x, y), 0.43, fc="white", ec="none", zorder=6))
        ax.add_patch(Circle((x, y), 0.37, fc=a.color, ec="none", zorder=7))
        ax.text(x, y + .02, a.id, ha="center", va="center", fontsize=7.5,
                fontweight="bold", color="white", zorder=8)

    ax.set_xlim(-0.6, cols - 0.4)
    ax.set_ylim(rows - 0.4, -0.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    if legend:
        key = [
            Line2D([], [], marker="o", ls="none", ms=11, mfc=KEY_GRAY, mec="white", label="Robot (now)"),
            Line2D([], [], marker="o", ls="none", ms=6, mfc="white", mec=KEY_GRAY, mew=1.6, label="Start"),
            Line2D([], [], marker="s", ls="none", ms=9, mfc=to_rgba(KEY_GRAY, .15), mec=KEY_GRAY,
                   mew=1.6, label="Goal"),
            Line2D([], [], color=KEY_GRAY, lw=2.2, label="Route ahead"),
            Line2D([], [], color=KEY_GRAY, lw=2.2, alpha=0.3, label="Route travelled"),
            Patch(fc=WALL, ec=WALL_EDGE, hatch="////", label="Wall / obstacle"),
        ]
        legends = [fig.legend(handles=key, loc="lower left", bbox_to_anchor=(0.01, 0.01 + 0.055 * robot_rows),
                              ncol=6, frameon=False, fontsize=9.5, labelcolor=INK, handlelength=1.8,
                              columnspacing=1.6, title="Key", title_fontsize=9.5, alignment="left")]
        if agents:
            robots = [Line2D([], [], marker="o", ls="none", ms=10, mfc=a.color, mec="white", label=a.id)
                      for a in agents]
            legends.append(fig.legend(handles=robots, loc="lower left", bbox_to_anchor=(0.01, 0.0),
                                      ncol=8, frameon=False, fontsize=9.5, labelcolor=INK,
                                      handlelength=1.0, columnspacing=1.4, title="Robots",
                                      title_fontsize=9.5, alignment="left"))
        for lg in legends:
            lg.get_title().set_color(SUB)
            lg.get_title().set_fontweight("bold")
    return fig


def figure_image(fig):
    """Render a figure to a PIL image at its native pixel size."""
    from PIL import Image

    fig.canvas.draw()
    return Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")


def cell_at_pixel(fig, px: float, py: float, rows: int, cols: int):
    """Grid cell (x, y) under a pixel of the rendered figure (origin top-left), or None."""
    ax = fig.axes[0]
    height = fig.canvas.get_width_height()[1]
    gx, gy = ax.transData.inverted().transform((px, height - py))
    x, y = int(round(gx)), int(round(gy))
    if 0 <= x < cols and 0 <= y < rows:
        return x, y
    return None
