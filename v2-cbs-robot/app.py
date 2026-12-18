"""Streamlit UI for the CBS Multi-Agent Pathfinding Simulator.

Run with:
    streamlit run app.py
"""
from __future__ import annotations
import math
import time

import matplotlib.pyplot as plt
import streamlit as st

from cbs_sim.api import SimulatorAPI
from cbs_sim.render import cell_at_pixel, draw_scene, figure_image
from cbs_sim.types import Cell
from streamlit_image_coordinates import streamlit_image_coordinates


st.set_page_config(page_title="CBS Pathfinder", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      .block-container { padding: 1.5rem 2rem; max-width: 100%; }
      [data-testid="stSidebar"] { border-right: 1px solid #e3e6ea; }
      div[data-testid="stSidebarUserContent"] { padding-top: 1rem; }
      [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e3e6ea; border-radius: 8px; padding: 10px 14px;
      }
      [data-testid="stMetricLabel"] p { color: #59636e; font-size: 12px; }
      [data-testid="stMetricValue"] { font-size: 22px; font-weight: 600; }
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
    st.caption(f"{'Running' if api.running else 'Idle'}  ·  t = {api.tick}")
    st.divider()

    st.markdown("**Simulation**")
    s1, s2, s3 = st.columns(3)
    with s1:
        if st.button("Pause" if api.running else "Start", width="stretch"):
            api.request("POST", "/sim/stop" if api.running else "/sim/start")
            st.rerun()
    with s2:
        if st.button("Reset", width="stretch"):
            api.request("POST", "/sim/reset")
            st.rerun()
    with s3:
        if st.button("Solve", width="stretch"):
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

    if st.button("Regenerate world", width="stretch"):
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
        "Refresh prediction",
        width="stretch",
        disabled=(cfg.congestion_mode == "off"),
    ):
        api.request("POST", "/predict")
        st.rerun()

    st.divider()
    st.markdown(f"**Agents ({len(api.agents)})**")
    a1, a2 = st.columns(2)
    with a1:
        if st.button("Shuffle", width="stretch"):
            api.request("POST", "/agents/shuffle", {"count": len(api.agents)})
            st.rerun()
    with a2:
        if st.button("Add", width="stretch"):
            api.request("POST", "/agents")
            st.rerun()

    if api.agents:
        st.markdown("**Place by clicking**")
        ids = [a.id for a in api.agents]
        place_id = st.selectbox("Robot", ids, key="place_id")
        place_kind = st.radio("Click sets", ["Start", "Goal"], horizontal=True, key="place_kind")
        st.caption("Click any cell on the grid. Clicking a wall removes it.")

    for a in api.agents:
        row_l, row_r = st.columns([5, 1])
        with row_l:
            st.markdown(
                f"<div style='font-size:12px;line-height:1.4'>"
                f"<span style='color:{a.color};font-size:14px'>●</span> "
                f"<code>{a.id}</code> "
                f"<span style='color:#59636e'>({a.start.x},{a.start.y})→({a.goal.x},{a.goal.y})</span> "
                f"<span style='color:#59636e'>★{a.priority}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            p1, p2, p3 = st.columns(3)
            for col, prio in zip((p1, p2, p3), (1, 2, 3)):
                with col:
                    label = f"**{prio}**" if a.priority == prio else f"{prio}"
                    if st.button(label, key=f"prio_{a.id}_{prio}", width="stretch"):
                        api.request("PUT", f"/agents/{a.id}", {"priority": prio})
                        st.rerun()
        with row_r:
            if st.button("✕", key=f"del_{a.id}"):
                api.request("DELETE", f"/agents/{a.id}")
                st.rerun()


# ===================== Header & metrics =====================
st.markdown("## Multi-agent path planner")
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
    fig = draw_scene(api)
    image = figure_image(fig)
    click = streamlit_image_coordinates(image, width="stretch", key="grid_click", cursor="crosshair")
    if click and api.agents and click.get("unix_time") != st.session_state.get("last_click"):
        st.session_state["last_click"] = click.get("unix_time")
        cell = cell_at_pixel(
            fig, click["x"] * image.width / click["width"], click["y"] * image.height / click["height"],
            api.grid.rows, api.grid.cols,
        )
        if cell:
            field = st.session_state.get("place_kind", "Start").lower()
            aid = st.session_state.get("place_id", api.agents[0].id)
            res = api.request("PUT", f"/agents/{aid}", {field: Cell(*cell)})
            if res.status == 200:
                st.toast(f"{aid} {field} set to ({cell[0]},{cell[1]})")
            else:
                st.toast(res.data["error"])
            plt.close(fig)
            st.rerun()
    plt.close(fig)
    if api.solution:
        status = ""
    elif api.plan_error:
        status = f"  ·  no plan: {api.plan_error}"
    elif api.last_result is None:
        status = "  ·  no plan yet: press Solve"
    else:
        status = "  ·  no plan found within the solver's limits (try Shuffle)"
    st.caption(f"t = {api.tick}{status}")


with right:
    tab_logs, tab_tree, tab_api = st.tabs(["Logs", "Constraint tree", "API calls"])

    with tab_logs:
        colors = {
            "info": "#59636e", "conflict": "#b42318", "constraint": "#9a6700",
            "solve": "#1a7f37", "ml": "#6f42c1", "warn": "#bc4c00",
        }
        rows_html = []
        for entry in reversed(api.logs[-200:]):
            ts = time.strftime("%H:%M:%S", time.localtime(entry.time / 1000))
            color = colors.get(entry.level, "#59636e")
            rows_html.append(
                f"<div><span style='color:#8c959f'>{ts}</span> "
                f"<span style='color:{color};font-weight:600'>"
                f"[{entry.level.upper()}]</span> "
                f"<span style='color:#1f2328'>{entry.message}</span></div>"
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
                "open": "#0969da", "expanded": "#1f2328",
                "goal": "#1a7f37", "pruned": "#8c959f",
            }

            def render(node_id: int, depth: int) -> str:
                node = next((n for n in tree if n.id == node_id), None)
                if not node:
                    return ""
                color = status_color.get(node.status, "#1f2328")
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
            "GET": "#0969da", "POST": "#1a7f37",
            "PUT": "#9a6700", "DELETE": "#b42318",
        }
        rows_html = []
        for c in reversed(api.api_calls[-150:]):
            ts = time.strftime("%H:%M:%S", time.localtime(c.at / 1000))
            mcolor = method_colors.get(c.method, "#59636e")
            scolor = "#b42318" if c.status >= 400 else "#1a7f37"
            rows_html.append(
                f"<div><span style='color:#8c959f'>{ts}</span> "
                f"<span style='color:{mcolor};font-weight:600;display:inline-block;"
                f"width:48px'>{c.method}</span> "
                f"<span style='color:#1f2328'>{c.path}</span> "
                f"<span style='color:{scolor}'>{c.status}</span> "
                f"<span style='color:#59636e'>{c.duration_ms:.1f}ms</span></div>"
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
