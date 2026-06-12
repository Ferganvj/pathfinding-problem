"""Streamlit UI for the CBS Multi-Agent Pathfinding Simulator.

Run with:
    streamlit run app.py
"""
from __future__ import annotations
import math
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
import streamlit as st

from cbs_sim.api import SimulatorAPI


st.set_page_config(page_title="CBS Pathfinder", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      .block-container { padding: 1rem 1.5rem; max-width: 100%; }
      .stApp { background: #0b0f17; color: #e2e8f0; }
      [data-testid="stSidebar"] { background: #0d121d; }
      [data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; }
      div[data-testid="stSidebarUserContent"] { padding-top: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_api() -> SimulatorAPI:
    return SimulatorAPI()


api = get_api()
cfg = api.config


# ===================== Sidebar — Configuration =====================
with st.sidebar:
    st.markdown("### CBS Planner")
    st.caption(f"{'🟢 RUNNING' if api.running else '⚪ IDLE'}   ·   t = {api.tick}")
    st.divider()

    st.markdown("**Simulation**")
    s1, s2, s3 = st.columns(3)
    with s1:
        if st.button("⏸ Pause" if api.running else "▶ Start", use_container_width=True):
            api.request("POST", "/sim/stop" if api.running else "/sim/start")
            st.rerun()
    with s2:
        if st.button("↺ Reset", use_container_width=True):
            api.request("POST", "/sim/reset")
            st.rerun()
    with s3:
        if st.button("⚙ Solve", use_container_width=True):
            api.request("POST", "/plan")
            st.rerun()

    speed = st.slider("Speed (ms / step)", 50, 950, cfg.speed_ms, 25)
    if speed != cfg.speed_ms:
        api.request("PUT", "/config", {"speed_ms": speed})
        st.rerun()

    st.divider()
    st.markdown("**Grid**")
    rows = st.slider("Rows", 8, 28, cfg.rows)
    cols = st.slider("Cols", 10, 36, cfg.cols)
    density_pct = st.slider("Obstacles %", 0, 35, int(cfg.obstacle_density * 100))
    if (
        rows != cfg.rows
        or cols != cfg.cols
        or density_pct != int(cfg.obstacle_density * 100)
    ):
        api.request(
            "PUT",
            "/config",
            {"rows": rows, "cols": cols, "obstacle_density": density_pct / 100},
        )
        st.rerun()

    if st.button("🎲 Regenerate world", use_container_width=True):
        api.request("POST", "/grid")
        st.rerun()

    st.divider()
    st.markdown("**Predictive congestion**")
    modes = ["off", "static", "predictive"]
    mode = st.selectbox("Mode", modes, index=modes.index(cfg.congestion_mode))
    if mode != cfg.congestion_mode:
        api.request("PUT", "/config", {"congestion_mode": mode})
        st.rerun()

    weight = st.slider(
        "Avoidance weight", 0.0, 10.0, float(cfg.congestion_weight), 0.5,
        disabled=(cfg.congestion_mode == "off"),
    )
    if weight != cfg.congestion_weight:
        api.request("PUT", "/config", {"congestion_weight": weight})
        st.rerun()

    if st.button(
        "🧠 Refresh prediction",
        use_container_width=True,
        disabled=(cfg.congestion_mode == "off"),
    ):
        api.request("POST", "/predict")
        st.rerun()

    st.divider()
    st.markdown(f"**Agents ({len(api.agents)})**")
    a1, a2 = st.columns(2)
    with a1:
        if st.button("🎲 shuffle", use_container_width=True):
            api.request("POST", "/agents/shuffle", {"count": len(api.agents)})
            st.rerun()
    with a2:
        if st.button("➕ add", use_container_width=True):
            api.request("POST", "/agents")
            st.rerun()

    for a in api.agents:
        row_l, row_r = st.columns([5, 1])
        with row_l:
            st.markdown(
                f"<div style='font-size:12px;line-height:1.4'>"
                f"<span style='color:{a.color};font-size:14px'>●</span> "
                f"<code>{a.id}</code> "
                f"<span style='color:#94a3b8'>({a.start.x},{a.start.y})→({a.goal.x},{a.goal.y})</span> "
                f"<span style='color:#fbbf24'>★{a.priority}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            p1, p2, p3 = st.columns(3)
            for col, prio in zip((p1, p2, p3), (1, 2, 3)):
                with col:
                    label = f"**{prio}**" if a.priority == prio else f"{prio}"
                    if st.button(label, key=f"prio_{a.id}_{prio}", use_container_width=True):
                        api.request("PUT", f"/agents/{a.id}", {"priority": prio})
                        st.rerun()
        with row_r:
            if st.button("✕", key=f"del_{a.id}"):
                api.request("DELETE", f"/agents/{a.id}")
                st.rerun()


# ===================== Header & metrics =====================
st.markdown("## CBS Multi-Agent Pathfinder")
st.caption(
    f"grid {cfg.cols}×{cfg.rows}  ·  {len(api.agents)} agents  ·  "
    f"congestion: {cfg.congestion_mode}"
)

m = api.metrics
mc = st.columns(6)
metric_specs = [
    ("Total cost", f"{m.total_cost:.1f}" if math.isfinite(m.total_cost) else "∞"),
    ("CT nodes", str(m.ct_nodes_expanded)),
    ("Conflicts", f"{m.conflicts_resolved}/{m.conflicts_detected}"),
    ("Compute", f"{m.computation_ms:.1f} ms"),
    ("Makespan", str(m.makespan)),
    ("A* expansions", str(m.low_level_expansions)),
]
for col, (label, val) in zip(mc, metric_specs):
    col.metric(label, val)


# ===================== Visualization + side panel =====================
left, right = st.columns([2, 1])

with left:
    fig, ax = plt.subplots(figsize=(11, 7), facecolor="#070a10")
    ax.set_facecolor("#0b0f17")
    rows_n, cols_n = api.grid.rows, api.grid.cols

    # Heatmap
    if cfg.congestion_mode != "off":
        heat = np.array(api.congestion.base).reshape(rows_n, cols_n)
        ax.imshow(
            heat, cmap="plasma", alpha=0.45,
            extent=(-0.5, cols_n - 0.5, rows_n - 0.5, -0.5),
            vmin=0, vmax=1, interpolation="bilinear",
        )

    # Grid lines
    for x in range(cols_n + 1):
        ax.axvline(x - 0.5, color="white", alpha=0.05, lw=0.5)
    for y in range(rows_n + 1):
        ax.axhline(y - 0.5, color="white", alpha=0.05, lw=0.5)

    # Obstacles
    for k in api.grid.obstacles:
        sx, sy = map(int, k.split(","))
        ax.add_patch(Rectangle(
            (sx - 0.45, sy - 0.45), 0.9, 0.9,
            facecolor="#ffffff14", edgecolor="#ffffff26", lw=0.7,
        ))

    # Paths
    if api.solution:
        for a in api.agents:
            p = api.solution.get(a.id)
            if p and len(p) > 1:
                xs = [c.x for c in p]
                ys = [c.y for c in p]
                ax.plot(xs, ys, color=a.color, alpha=0.55, lw=2.2,
                        ls="--", solid_capstyle="round")

    # Starts (rings) and goals (diamonds)
    for a in api.agents:
        ax.add_patch(Circle(
            (a.start.x, a.start.y), 0.32, fill=False, edgecolor=a.color, lw=2,
        ))
        gs = 0.34
        ax.add_patch(Polygon(
            [(a.goal.x, a.goal.y - gs), (a.goal.x + gs, a.goal.y),
             (a.goal.x, a.goal.y + gs), (a.goal.x - gs, a.goal.y)],
            closed=True, facecolor=a.color + "33", edgecolor=a.color, lw=1.5,
        ))

    # Agent positions at current tick
    for a in api.agents:
        if api.solution and api.solution.get(a.id):
            p = api.solution[a.id]
            t = min(api.tick, len(p) - 1)
            pos = p[t]
        else:
            pos = a.start
        ax.add_patch(Circle(
            (pos.x, pos.y), 0.36, facecolor=a.color, edgecolor="black", lw=1,
        ))
        ax.text(pos.x, pos.y, a.id, ha="center", va="center", fontsize=8,
                fontweight="bold", color="#0b0f17", family="monospace")

    ax.set_xlim(-0.7, cols_n - 0.3)
    ax.set_ylim(rows_n - 0.3, -0.7)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#1f2937")

    ax.text(
        0.01, 0.98, f"t = {api.tick}{'' if api.solution else '  ·  no plan'}",
        transform=ax.transAxes, va="top", color="white",
        fontsize=10, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", fc="#00000066", ec="#ffffff20"),
    )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


with right:
    tab_logs, tab_tree, tab_api = st.tabs(["Logs", "Constraint tree", "API calls"])

    with tab_logs:
        colors = {
            "info": "#94a3b8", "conflict": "#f43f5e", "constraint": "#fbbf24",
            "solve": "#34d399", "ml": "#e879f9", "warn": "#fb923c",
        }
        rows_html = []
        for entry in reversed(api.logs[-200:]):
            ts = time.strftime("%H:%M:%S", time.localtime(entry.time / 1000))
            color = colors.get(entry.level, "#cbd5e1")
            rows_html.append(
                f"<div><span style='color:#64748b'>{ts}</span> "
                f"<span style='color:{color};font-weight:600'>"
                f"[{entry.level.upper()}]</span> "
                f"<span style='color:#e2e8f0'>{entry.message}</span></div>"
            )
        st.markdown(
            "<div style='max-height:520px;overflow-y:auto;font-family:monospace;"
            f"font-size:11px;line-height:1.55'>{''.join(rows_html) or '<i>no events yet</i>'}</div>",
            unsafe_allow_html=True,
        )

    with tab_tree:
        if api.last_result and api.last_result.tree:
            tree = api.last_result.tree
            children_map: dict = {}
            for n in tree:
                children_map.setdefault(n.parent_id, []).append(n)
            status_color = {
                "open": "#38bdf8", "expanded": "#e2e8f0",
                "goal": "#34d399", "pruned": "#64748b",
            }

            def render(node_id: int, depth: int) -> str:
                node = next((n for n in tree if n.id == node_id), None)
                if not node:
                    return ""
                color = status_color.get(node.status, "#e2e8f0")
                desc = "root"
                if node.added_constraint:
                    ac = node.added_constraint
                    if ac.kind == "vertex":
                        desc = f"+v {ac.agent_id}@({ac.cell.x},{ac.cell.y})t={ac.time}"
                    else:
                        desc = (
                            f"+e {ac.agent_id} ({ac.from_cell.x},{ac.from_cell.y})"
                            f"→({ac.to_cell.x},{ac.to_cell.y})t={ac.time}"
                        )
                cost_s = f"{node.cost:.1f}" if math.isfinite(node.cost) else "∞"
                strike = "text-decoration:line-through;" if node.status == "pruned" else ""
                line = (
                    f"<div style='padding-left:{depth * 16}px;color:{color};{strike}'>"
                    f"#{node.id} c={cost_s} {desc}{' ⚠' if node.conflict else ''}</div>"
                )
                for k in children_map.get(node.id, []):
                    line += render(k.id, depth + 1)
                return line

            html = render(tree[0].id, 0)
            st.markdown(
                "<div style='max-height:520px;overflow-y:auto;font-family:monospace;"
                f"font-size:11px;line-height:1.55'>{html}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Run the planner to see the CBS constraint tree.")

    with tab_api:
        method_colors = {
            "GET": "#38bdf8", "POST": "#34d399",
            "PUT": "#fbbf24", "DELETE": "#f43f5e",
        }
        rows_html = []
        for c in reversed(api.api_calls[-150:]):
            ts = time.strftime("%H:%M:%S", time.localtime(c.at / 1000))
            mcolor = method_colors.get(c.method, "#cbd5e1")
            scolor = "#f43f5e" if c.status >= 400 else "#34d399"
            rows_html.append(
                f"<div><span style='color:#64748b'>{ts}</span> "
                f"<span style='color:{mcolor};font-weight:600;display:inline-block;"
                f"width:48px'>{c.method}</span> "
                f"<span style='color:#e2e8f0'>{c.path}</span> "
                f"<span style='color:{scolor}'>{c.status}</span> "
                f"<span style='color:#94a3b8'>{c.duration_ms:.1f}ms</span></div>"
            )
        st.markdown(
            "<div style='max-height:520px;overflow-y:auto;font-family:monospace;"
            f"font-size:11px;line-height:1.55'>{''.join(rows_html) or '<i>no requests yet</i>'}</div>",
            unsafe_allow_html=True,
        )


# ===================== Auto-tick when running =====================
if api.running:
    time.sleep(api.config.speed_ms / 1000)
    api.request("POST", "/sim/tick")
    if api.config.congestion_mode == "predictive" and api.tick % 4 == 0:
        api.request("POST", "/predict")
    st.rerun()
