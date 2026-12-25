"""Tests for the realism effects (perception/synth.py `Realism`) and the perception
options that handle them (perception/pipeline.py `DetectParams`).

The safety rule throughout: with the options on, no obstacle cell is ever
reported FREE, under any effect or box colour tested here.
"""
import os
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from perception.pipeline import DetectParams, Perception
from perception.scenario import COLOURS, score_session, table_session
from perception.synth import Box, Realism, Renderer, Robot, Scene, default_rig

RIG = default_rig()
SPEC, CAM, POSE = RIG
ALL = DetectParams(lighting="local", robot_shadows=True, edges=True, marker_retry=True)
EFFECTS = {"none": Realism(), "shadows": Realism(shadows=0.35), "drift": Realism(uneven=0.2, drift_s=6.0),
           "phone": Realism.preset("phone"), "harsh": Realism.preset("harsh")}
_sessions = {}


def session(effect, colours="cardboard"):
    if (effect, colours) not in _sessions:
        rend = Renderer(*RIG, seed=3, realism=EFFECTS[effect])
        truth = table_session(colours)
        _sessions[(effect, colours)] = (truth, [rend.render(t.scene) for t in truth])
    return _sessions[(effect, colours)]


# --- the renderer ---------------------------------------------------------------------

def test_realism_off_renders_exactly_as_before():
    scene = Scene(boxes=[Box(160, 110, 230, 170, 40)], robots=[Robot(10, 75, 75)])
    a = Renderer(*RIG, seed=3).render(scene)
    b = Renderer(*RIG, seed=3, realism=Realism()).render(scene)
    assert np.array_equal(a, b)


def test_shadows_fall_away_from_the_light_and_only_on_the_table():
    box = Box(300, 180, 350, 230, 80, (60, 95, 150))
    scene = Scene(boxes=[box])
    rz = Realism(shadows=0.5, light_azimuth_deg=180, light_elevation_deg=45)   # light towards -x: shadow to +x
    off = Renderer(*RIG, seed=3, noise=0).render(scene).astype(float)
    on = Renderer(*RIG, seed=3, noise=0, realism=rz).render(scene).astype(float)
    from perception.rig import project

    def px(x, y, z=0.0):
        u, v = project(CAM, POSE, [[x, y, z]])[0]
        return int(round(v)), int(round(u))
    assert on[px(380, 205)].mean() < 0.7 * off[px(380, 205)].mean()             # in the shadow, beyond +x
    assert abs(on[px(270, 205)].mean() - off[px(270, 205)].mean()) < 3          # the lit side: unchanged
    assert abs(on[px(325, 205, -80)].mean() - off[px(325, 205, -80)].mean()) < 3  # the box top: no shadow


def test_uneven_light_stays_in_range_and_drift_moves_the_bright_patch():
    r = Renderer(*RIG, seed=3, noise=0, realism=Realism(uneven=0.25, drift_s=2.0))
    fields = []
    for _ in range(31):
        f = r._light_field()
        r._frames += 1
        fields.append(f)
    assert 0.75 - 1e-3 <= fields[0].min() and fields[0].max() <= 1.25 + 1e-3
    peak = lambda f: np.unravel_index(np.argmax(f), f.shape)
    assert np.hypot(*np.subtract(peak(fields[0]), peak(fields[15]))) > 100     # half a turn later: elsewhere


def test_presets_toggles_and_camera_effects():
    assert Realism.preset("off").active() == []
    assert set(Realism.preset("harsh").active()) == set(Realism.EFFECTS)
    with pytest.raises(ValueError):
        Realism.preset("cinematic")
    r = Realism().toggled("blur")
    assert r.active() == ["blur"] and r.toggled("blur").active() == []
    scene = Scene(robots=[Robot(10, 75, 75)])
    plain = Renderer(*RIG, seed=3).render(scene)
    for rz in (Realism(blur_px=1.0), Realism(jpeg=50), Realism(flicker=0.05)):
        r = Renderer(*RIG, seed=3, realism=rz)
        imgs = [r.render(scene) for _ in range(5)]                 # flicker varies per frame
        assert all(i.shape == plain.shape and i.dtype == plain.dtype for i in imgs)
        assert any(not np.array_equal(i, plain) for i in imgs)


# --- perception under the effects -------------------------------------------------------

@pytest.mark.parametrize("effect,colours", [("none", "table-like"), ("shadows", "grey"), ("drift", "grey"),
                                            ("phone", "table-like"), ("harsh", "cardboard")])
def test_no_obstacle_is_missed_with_the_options_on(effect, colours):
    truth, frames = session(effect, colours)
    rep = score_session(truth, frames, params=ALL, rig=RIG)
    assert rep["missed"] == [], f"obstacle cells reported free under {effect} with {colours} boxes"
    assert rep["robots"] == [] and rep["health"] == []
    # A robot whose marker isn't seen must never stand on a FREE cell. (Before its marker
    # has been seen once, its body reads as an obstacle, BLOCKED, which is just as safe.)
    assert rep["hidden_free"] == []


def test_table_coloured_boxes_need_the_edge_option():
    truth, frames = session("none", "table-like")
    assert score_session(truth, frames, rig=RIG)["missed"]                          # the M4 pipeline misses them
    assert not score_session(truth, frames, params=replace(DetectParams(), edges=True), rig=RIG)["missed"]


def test_local_lighting_handles_a_drifting_light():
    truth, frames = session("drift", "grey")
    ref = len(score_session(truth, frames, rig=RIG)["false"])
    local = score_session(truth, frames, params=replace(DetectParams(), lighting="local"), rig=RIG)
    assert local["missed"] == [] and len(local["false"]) < ref / 10


def test_marker_retry_recovers_markers_through_a_phone_stream():
    truth, frames = session("phone", "cardboard")
    ref = score_session(truth, frames, rig=RIG)
    retry = score_session(truth, frames, params=replace(DetectParams(), marker_retry=True), rig=RIG)
    rate = lambda r: len(r["dropped"]) / r["robot_frames"]
    assert rate(retry) < rate(ref) / 4 and retry["robots"] == []


def test_robot_shadows_find_the_light_and_mask_the_shadows():
    truth, frames = session("shadows", "cardboard")
    per = Perception(SPEC, CAM, replace(DetectParams(), robot_shadows=True))
    per.capture_reference(frames[:10])
    for i, f in enumerate(frames[10:60]):
        per.process(f, i / 30)
    rz = EFFECTS["shadows"]
    az, el = np.radians(rz.light_azimuth_deg), np.radians(rz.light_elevation_deg)
    want = -np.array([np.cos(az), np.sin(az)]) * SPEC.robot_height_mm / np.tan(el)
    got = per.shadow_offset
    angle = np.degrees(np.arccos(got @ want / np.linalg.norm(got) / np.linalg.norm(want)))
    assert angle < 30 and 0.5 < np.linalg.norm(got) / np.linalg.norm(want) < 2.0   # 10° bins; about 23° here
    ref = len(score_session(truth, frames, rig=RIG)["false"])
    masked = score_session(truth, frames, params=replace(DetectParams(), robot_shadows=True), rig=RIG)
    assert masked["missed"] == [] and len(masked["false"]) < 0.7 * ref


# --- the virtual table and the live app -----------------------------------------------------

def test_virtual_table_switches_effects_and_box_colours():
    from sources.virtual import VirtualTable
    vt = VirtualTable(Renderer(*RIG, seed=3))
    assert vt.toggle_effect("shadows") and vt.realism.active() == ["shadows"]
    assert not vt.toggle_effect("shadows")
    assert [vt.cycle_box_colour() for _ in range(3)] == ["grey", "table-like", "cardboard"]
    vt.cycle_box_colour()
    assert vt.place_box(300, 200).colour == COLOURS["grey"][0]


def test_live_app_switches_perception_options():
    from live.app import LiveApp
    from sources.virtual import VirtualTable
    app = LiveApp(VirtualTable(Renderer(*RIG, seed=3)), SPEC, CAM, threaded=False)
    assert app.perception_options() == list(LiveApp.PERCEPTION_OPTIONS)            # the measured-best set
    assert not app.toggle_perception("edges") and "edges" not in app.perception_options()
    assert not app.toggle_perception("lighting") and app.perception.p.lighting == "global"
    assert "Perception edges: off" in [line.text for line in app.log]


def test_the_live_window_runs_with_realism_and_the_reference_pipeline(tmp_path):
    from scripts import live
    live.main(["--virtual", "--no-improve", "--realism", "phone", "--perception", "reference", "--frames", "60",
               "--screenshot", str(tmp_path / "w.png")])
    assert (tmp_path / "w.png").exists()
