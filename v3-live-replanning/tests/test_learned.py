"""M7 and M8: the learned floor model, how it is combined, and the self-improvement loop.

Small models and few frames, so this runs in about a minute; the real numbers come
from scripts/train_floor.py and scripts/improve_demo.py.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from learn.anomaly import EmptyTable, cast_shadows
from learn.collect import Collector, load_cases
from learn.combine import combine
from learn.data import KINDS, TRAIN_KINDS, UNSEEN, Frames, make_frames, make_session, tile_truth, training_tiles
from learn.evaluate import blocked_cells, report
from learn.features import N_FEATURES, NAMES, TILES_PER_CELL, to_cells
from learn.gate import compare
from learn.improve import ImproveSettings, InUse, SelfImprover, _Watch, live_split
from learn.model import SURE, FloorModel, calibrate, calibration_set, train
from learn.registry import BASE, Registry
from perception.cells import AMBIGUOUS, CLEAR, MOVING, OCCUPIED
from perception.pipeline import DetectParams, Perception
from perception.scenario import beside_session, score_session, table_session
from perception.synth import Box, Hand, Realism, Renderer, Robot, Scene, default_rig
from sources.camera import Frame
from world import BLOCKED, FREE

RIG = default_rig()
SPEC, CAM, POSE = RIG
ALL = dict(lighting="local", robot_shadows=True, edges=True, marker_retry=True)


@pytest.fixture(scope="module")
def data():
    """A few labelled sessions of every kind."""
    return make_frames(700_000, 2 * len(KINDS), KINDS, frames=4, workers=6)


@pytest.fixture(scope="module")
def shipped():
    return FloorModel.load(BASE)


def copy_of(model):
    return FloorModel([[(w.copy(), b.copy()) for w, b in n] for n in model.nets], model.mean, model.std, model.temperature,
                      model.clear_below, model.unknown_above, model.block_above, dict(model.manifest))


def careless(model):
    """Calls everything floor, and is sure of it."""
    m = copy_of(model)
    for n in m.nets:
        w, b = n[-1]
        n[-1] = (w * 0.05, b - 12)
    m.clear_below = 0.5
    return m


# --- data and model -------------------------------------------------------------------------

def test_labels_are_exact_and_sessions_repeat(data):
    assert data.features.shape[1:] == (SPEC.rows * TILES_PER_CELL, SPEC.cols * TILES_PER_CELL, N_FEATURES)
    assert not (data.occupied & data.empty).any()
    again = make_session((700_001, KINDS[1], 4))
    i = data.session == 700_001
    assert np.array_equal(again.tiles, data.tiles[i]) and np.array_equal(again.features, data.features[i])
    assert not set(UNSEEN) & set(TRAIN_KINDS)                 # new objects and wooden tables are for testing only


def test_boxes_beside_robots_count_in_the_truth():
    """The area where a robot's shadow is expected must be scored like any other."""
    d = make_session((700_005, "beside", 6))
    assert d.occupied.any(axis=(1, 2)).all()
    per, frame, _ = looking(Scene(boxes=[Box(210, 105, 250, 145, 40, (120, 124, 126))], robots=[Robot(10, 175, 125)]))
    _, occupied, _ = tile_truth(per, frame.objects, SPEC)
    assert occupied[2, 4]


def test_the_shipped_model_misses_less_and_blocks_less(data, shipped):
    old, new = report(None, data)["all"], report(shipped, data)["all"]
    assert new["missed"] < 0.5 * old["missed"] and new["false"] < 0.9 * old["false"]


def test_training_learns_and_calibration_keeps_to_its_risk(data):
    x, y = training_tiles(data, 200)
    m = train(x, y, members=2, epochs=25)
    p, _ = m.tiles(x)
    assert ((p > 0.5) == (y > 0.5)).mean() > 0.93
    found = calibrate(m, calibration_set(data))
    assert found["sessions"] < 49 and m.clear_below == 0      # too little evidence to clear anything
    found = calibrate(m, calibration_set(data), risk=0.2)
    assert 0 < m.clear_below <= SURE
    live = copy_of(m)
    live.unknown_above = 0.6                                  # a live model that misses little
    calibrate(m, calibration_set(data), risk=0.2, live=live)
    missed = lambda k: int((data.occupied & ~blocked_cells(k, data)).sum())
    assert missed(m) <= missed(live)


def test_model_files_are_checked(tmp_path, shipped):
    f = tmp_path / "m.npz"
    m = copy_of(shipped)
    m.save(f)
    x = np.random.default_rng(0).normal(size=(50, N_FEATURES)).astype(np.float32)
    assert np.allclose(FloorModel.load(f).tiles(x)[0], shipped.tiles(x)[0])
    f.write_bytes(f.read_bytes()[:-1] + b"?")
    with pytest.raises(ValueError, match="checksum"):
        FloorModel.load(f)
    m.save(f)
    info = json.loads(f.with_suffix(".json").read_text())
    f.with_suffix(".json").write_text(json.dumps({**info, "features": NAMES[:-1]}))
    with pytest.raises(ValueError, match="other features"):
        FloorModel.load(f)


# --- the combination rule -----------------------------------------------------------------------

class Limits:
    clear_below, unknown_above, block_above = 0.2, 0.9, 0.99


def rule(obs, block=0.0, clear=1.0, normal=True, free=False, guarded=False, lost=False):
    one = lambda v, t=float: np.array([[v]], t)
    return combine(one(obs, np.uint8), one(block), one(clear), one(normal, bool), Limits, one(free, bool),
                   one(guarded, bool), one(lost, bool))[0][0, 0]


def test_the_combination_rule():
    assert rule(CLEAR) == CLEAR and rule(OCCUPIED) == OCCUPIED
    assert rule(CLEAR, block=0.95) == MOVING                  # in doubt: UNKNOWN
    assert rule(CLEAR, block=0.995) == OCCUPIED               # either one saying so is enough
    assert rule(OCCUPIED, clear=0.1) == CLEAR                 # a shadow
    assert rule(OCCUPIED, clear=0.3) == OCCUPIED              # not sure enough
    assert rule(OCCUPIED, clear=0.1, normal=False) == OCCUPIED          # looks unlike the empty table
    assert rule(OCCUPIED, clear=0.1, lost=True) == OCCUPIED             # a robot just lost its marker here
    assert rule(OCCUPIED, clear=0.1, guarded=True) == OCCUPIED          # beside a robot
    assert rule(OCCUPIED, clear=0.1, guarded=True, free=True) == CLEAR  # but free already: don't take it back
    assert rule(MOVING, clear=0.0) == MOVING
    assert rule(AMBIGUOUS) == AMBIGUOUS                       # a robot's shadow, or something grey in it
    assert rule(AMBIGUOUS, clear=0.1, guarded=True) == CLEAR and rule(AMBIGUOUS, block=0.995) == OCCUPIED
    assert rule(AMBIGUOUS, clear=0.1, normal=False) == AMBIGUOUS


def test_the_empty_table_check_knows_shadows_but_not_objects():
    rend = Renderer(*RIG, seed=4, realism=Realism(shadows=0.5))
    per = Perception(SPEC, CAM, DetectParams(**ALL))
    per.keep_features = True
    assert per.capture_reference([rend.render(Scene()) for _ in range(4)])[0]
    per.process(rend.render(Scene()), 0.0)
    assert per.last_normal.mean() > 0.97
    per.forget_motion()
    per.process(rend.render(Scene(boxes=[Box(210, 160, 290, 240, 90, (110, 115, 118))])), 1.0)    # grey, like a shadow
    assert not per.last_normal[3:5, 4:6].all(axis=(0, 1)) and (per.last_occupied & per.last_normal).any()


@pytest.mark.parametrize("effect,colours", [("phone", "cardboard"), ("indoor", "table-like")])
def test_the_scripted_session_with_the_model(shipped, effect, colours):
    truth = table_session(colours)
    rend = Renderer(*RIG, seed=3, realism=Realism.preset(effect))
    frames = [rend.render(t.scene) for t in truth]
    old = score_session(truth, frames, params=DetectParams(**ALL), rig=RIG)
    new = score_session(truth, frames, params=DetectParams(**ALL, learned=True), rig=RIG, model=shipped)
    assert new["missed"] == [] and new["hidden_free"] == [] and new["health"] == []
    assert len(new["false"]) < 0.75 * len(old["false"])


@pytest.mark.parametrize("effect,with_model", [("indoor", False), ("indoor", True), ("phone", True)])
def test_a_box_beside_a_robot_is_never_free(shipped, effect, with_model):
    """Grey things next to a robot look like its shadow. They used to be reported free."""
    assert beside_session(shipped if with_model else None, effect) == 0


def test_robots_arent_boxed_in_by_their_own_shadows():
    rend = Renderer(*RIG, seed=3, realism=Realism(shadows=0.45, light_elevation_deg=45))
    per = Perception(SPEC, CAM, DetectParams(**ALL))
    per.capture_reference([rend.render(Scene()) for _ in range(5)])
    for i in range(20):
        per.process(rend.render(Scene()), i / 30)
    blocked = 0
    for i in range(90):                                       # three robots drive across an empty table
        bots = [Robot(10 + k, 60 + 4 * i, 75 + 125 * k) for k in range(3)]
        snap = per.process(rend.render(Scene(robots=bots)), (20 + i) / 30)
        if i >= 40:                                           # the first second goes to finding out where the light is
            blocked += int((snap.states == BLOCKED).sum())
    assert blocked == 0


def test_without_a_model_the_option_changes_nothing():
    rend = Renderer(*RIG, seed=3)
    frames = [rend.render(t.scene) for t in table_session()[:40]]
    pers = [Perception(SPEC, CAM, DetectParams(**ALL, learned=on)) for on in (False, True)]
    for p in pers:
        p.capture_reference(frames[:10])
    for i, f in enumerate(frames[10:]):
        a, b = (p.process(f, i / 30).states for p in pers)
        assert np.array_equal(a, b)


# --- collecting -------------------------------------------------------------------------------

def looking(scene, model=None, realism=None):
    """A Perception that has just processed one frame of `scene`, the frame, and its snapshot."""
    rend = Renderer(*RIG, seed=6, realism=realism or Realism(shadows=0.4))
    per = Perception(SPEC, CAM, DetectParams(**ALL, learned=True))
    per.keep_features = True
    per.set_model(model)
    assert per.capture_reference([rend.render(Scene()) for _ in range(4)])[0]
    img = rend.render(scene)
    return per, Frame(1, 5.0, img, rend.last_objects), per.process(img, 5.0)


def test_cases_carry_labels_that_dont_come_from_the_model(tmp_path, shipped):
    scene = Scene(boxes=[Box(210, 160, 290, 240, 60, (60, 95, 150))])
    per, frame, snap = looking(scene, shipped)
    col = Collector(tmp_path)
    ev = col.after_frame(per, frame, snap)
    assert ev["source"] == "renderer" and col.saved == 1
    case = load_cases(col.files())
    assert case.occupied[0, 3:5, 4:6].all() and set(case.kind) == {"live"}
    # without a renderer: only what the colour proves, and nothing about floor
    frame.objects = None
    ev = Collector(tmp_path / "b").evidence(per, frame, snap)
    assert ev["source"] == "colour" and (ev["tiles"] != 0).all()
    assert (ev["tiles"] == 1).sum() > 20 and not (ev["occupied"] & case.empty[0]).any()


def test_a_grey_box_or_a_shadow_proves_nothing_on_its_own(tmp_path):
    per, frame, snap = looking(Scene(boxes=[Box(210, 160, 290, 240, 60, (110, 115, 118))]))
    frame.objects = None
    assert Collector(tmp_path).evidence(per, frame, snap) is None


def test_a_robot_that_moved_on_proves_floor(tmp_path):
    from perception.synth import Robot
    per, frame, snap = looking(Scene(robots=[Robot(10, 125, 125)]))
    col = Collector(tmp_path)
    frame.objects = None
    col.evidence(per, frame, snap)
    rend = Renderer(*RIG, seed=6, realism=Realism(shadows=0.4))
    for k in range(6):                                       # it stands elsewhere now, and nothing moves any more
        img = rend.render(Scene(robots=[Robot(10, 325, 125)]))
        snap = per.process(img, 5.4 + k * 0.03)
    ev = col.evidence(per, Frame(2, snap.t, img), snap)
    assert "swept" in ev["source"]
    assert (to_cells(ev["tiles"], SPEC.rows, SPEC.cols)[2, 2] == 0).sum() >= 4


def test_a_hand_where_a_robot_stood_is_not_called_floor(tmp_path):
    per, frame, snap = looking(Scene(robots=[Robot(10, 125, 125)]))
    col = Collector(tmp_path)
    frame.objects = None
    col.evidence(per, frame, snap)
    rend = Renderer(*RIG, seed=6, realism=Realism(shadows=0.4))
    for k in range(6):                                        # pushed aside by a hand, which now rests there
        img = rend.render(Scene(robots=[Robot(10, 325, 125)], hands=[Hand(125, 125, 40)]))
        snap = per.process(img, 5.4 + k * 0.03)
    ev = col.evidence(per, Frame(2, snap.t, img), snap)
    assert ev is None or not (to_cells(ev["tiles"], SPEC.rows, SPEC.cols)[2, 2] == 0).any()


def test_nothing_is_saved_about_frames_the_model_didnt_look_at(tmp_path, shipped):
    """Switching the model off used to pair old features with new labels."""
    scene = Scene(boxes=[Box(210, 160, 290, 240, 60, (60, 95, 150))])
    per, frame, _ = looking(scene, shipped)
    per.keep_features = False
    per.p.learned = False
    col = Collector(tmp_path, gap_s=0, random_every_s=0)
    for k in range(5):
        snap = per.process(frame.image, 6.0 + k)
        assert per.last_features is None and col.after_frame(per, frame, snap) is None
    assert col.saved == 0


def test_a_scene_that_doesnt_change_is_saved_once(tmp_path, shipped):
    scene = Scene(boxes=[Box(210, 160, 290, 240, 60, (60, 95, 150))])
    per, frame, _ = looking(scene, shipped)
    col = Collector(tmp_path, gap_s=0, random_every_s=0)
    for k in range(10):
        col.after_frame(per, frame, per.process(frame.image, 6.0 + k))
    assert col.saved == 1


def test_a_persons_correction_and_a_new_reference_become_cases(tmp_path):
    per, _, _ = looking(Scene(boxes=[Box(200, 150, 250, 200, 60, (60, 95, 150))]))
    col = Collector(tmp_path)
    assert col.add_correction(per, (9, 6), True, 5.0) and col.add_correction(per, (4, 3), False, 6.0)
    assert not col.add_correction(per, (40, 3), False, 6.0)
    col.add_empty(per, 7.0)
    c = load_cases(col.files())
    assert c.empty[0, 6, 9] and c.empty[0].sum() == 1 and c.occupied[1, 3, 4] and c.empty[2].all()


def test_the_collection_stays_within_its_size(tmp_path):
    per, _, _ = looking(Scene())
    col = Collector(tmp_path, keep=8)
    for t in range(20):
        col.add_empty(per, float(t))
    numbers = [int(p.stem.split("-")[1]) for p in col.files()]
    assert len(numbers) == 8 and numbers[-1] == 20 and numbers[0] < 11             # old ones are still represented
    assert col.ever == 20 and Collector(tmp_path, keep=8).ever == 20               # and counted, also after a restart


def test_training_goes_on_once_the_collection_is_full(tmp_path, shipped):
    imp, per, _, _, _ = improver(tmp_path, shipped, min_new=10)
    imp.collector.keep, started = 12, []
    imp.start_cycle = lambda: started.append(imp.collector.ever) or setattr(imp, "_trained_on", imp.collector.ever)
    for k in range(60):
        imp.collector.add_empty(per, float(k))
        imp._training()
    assert started == [10, 20, 30, 40, 50, 60]


# --- the gate ------------------------------------------------------------------------------------

def test_the_gate_turns_away_worse_and_equal_models(data, shipped):
    bad = compare(careless(shipped), shipped, data)
    assert not bad.accepted and any("misses more" in r for r in bad.reasons)
    same = compare(copy_of(shipped), shipped, data)
    assert not same.accepted and same.reasons == ["no better than the live model"]
    timid = copy_of(shipped)
    timid.clear_below, timid.unknown_above = 0.0, 0.05       # blocks a lot more: safe, but useless
    assert not compare(timid, shipped, data).accepted


def test_the_gate_accepts_a_better_model_unless_the_scripted_sessions_fail(data, shipped):
    assert compare(shipped, None, data).accepted              # better than no model at all
    failed = compare(shipped, None, data, regression=lambda m: ["3 obstacle cells reported free"])
    assert not failed.accepted and failed.reasons == ["3 obstacle cells reported free"]


def live_frames(data, sessions):
    """A few frames as if collected live, spread over this many stretches of time."""
    live = data.pick(np.arange(12))
    live.kind = np.array(["live"] * 12)
    live.session = 9_000_000 + np.arange(12) % sessions
    return live


def test_a_little_luck_on_live_cases_isnt_enough(data, shipped, monkeypatch):
    """One false block less in one live frame used to be enough to replace the model."""
    import learn.gate as gate
    lucky, real = copy_of(shipped), gate.blocked_cells

    def view(m, d):
        b = real(m, d).copy()
        if m is lucky and "live" in d.kind:
            f, y, x = np.argwhere(~d.occupied & (d.kind == "live")[:, None, None])[0]
            b[f, y, x] = False
        else:
            b[(d.kind == "live")] |= d.empty[d.kind == "live"]
        return b
    monkeypatch.setattr(gate, "blocked_cells", view)
    assert not compare(lucky, shipped, Frames.join([data, live_frames(data, 1)])).accepted


def test_small_steps_cant_add_up(data, shipped, monkeypatch):
    """A model no worse than the live one is still refused if it misses more than the first one."""
    import learn.gate as gate
    new, live, first, real = copy_of(shipped), copy_of(shipped), copy_of(shipped), gate.blocked_cells
    lost = np.argwhere(data.occupied & real(shipped, data))[:12]

    def view(m, d):
        b = real(shipped, d).copy()
        if m is not first:                                    # both have come to miss the same dozen cells
            b[tuple(lost.T)] = False
        if m is live:
            b |= d.empty & (np.arange(b.size).reshape(b.shape) % 5 == 0)       # and the live one blocks more
        return b
    monkeypatch.setattr(gate, "blocked_cells", view)
    assert compare(new, live, data).accepted
    v = compare(new, live, data, first=first)
    assert not v.accepted and "started with" in v.reasons[0]


def test_live_cases_are_split_by_time(data):
    live = live_frames(data, 6)
    parts = [live_split(live, k) for k in ("train", "calibrate", "gate")]
    assert (np.sum(parts, 0) == 1).all()
    for k in np.unique(live.session):
        assert sum(p[live.session == k].any() for p in parts) == 1


def test_one_bad_slice_is_enough_to_refuse(data, shipped):
    """Better on average, but blind on one kind of scene."""
    blind = copy_of(shipped)
    bn = blocked_cells(blind, data)
    pale = data.kind == "pale"
    import learn.gate as gate
    real = gate.blocked_cells
    try:
        gate.blocked_cells = lambda m, d: np.where(pale[:, None, None], False, bn) if m is blind else real(m, d)
        v = compare(blind, None, data)
    finally:
        gate.blocked_cells = real
    assert not v.accepted and any("'pale'" in r for r in v.reasons)


# --- versions -----------------------------------------------------------------------------------------

def test_versions_go_live_and_back(tmp_path, shipped):
    reg = Registry(tmp_path)
    assert reg.live == "v1" and reg.versions() == ["v1"]
    v2 = reg.add(copy_of(shipped))
    assert v2 == "v2" and reg.live == "v1"
    reg.promote(v2, "better")
    assert Registry(tmp_path).live == "v2"                     # kept on disk
    assert reg.roll_back("worse after all") == "v1" and reg.live == "v1" and "v2" in reg.versions()
    assert reg.roll_back("again") is None
    assert [e["what"] for e in reg.events] == ["live", "live", "rolled back"]
    (tmp_path / "v2.npz").write_bytes(b"broken")
    with pytest.raises(ValueError):
        reg.promote("v2", "")
    assert reg.live == "v1"
    v3 = reg.add(copy_of(shipped))
    reg.promote(v3, "better")
    (tmp_path / "v3.npz").write_bytes(b"broken")              # damaged on disk while it is the live one
    assert reg.load_live() is not None and reg.live == "v1"


# --- the loop -------------------------------------------------------------------------------------------

def improver(tmp_path, shipped, **kw):
    scene = Scene(boxes=[Box(210, 160, 290, 240, 60, (60, 95, 150))])
    per, frame, snap = looking(scene)
    said = []
    imp = SelfImprover(per, tmp_path, ImproveSettings(trial_frames=5, watch_frames=5, **kw), said.append)
    return imp, per, frame, snap, said


def step(imp, per, frame, t):
    snap = per.process(frame.image, t)
    imp.after_frame(frame, snap)


def test_a_good_candidate_is_tried_and_goes_live(tmp_path, shipped):
    imp, per, frame, _, said = improver(tmp_path, shipped)
    v = imp.registry.add(copy_of(shipped))
    imp._training_on, imp._truth = 0, True
    imp._finished({"accepted": True, "reasons": ["fewer false blocks"], "version": v})
    assert per.shadow_model is not None and imp.registry.live == "v1"
    for k in range(5):
        step(imp, per, frame, 6 + k / 30)
    assert imp.registry.live == v and per.shadow_model is None and imp.watch is not None
    for k in range(5):
        step(imp, per, frame, 7 + k / 30)
    assert imp.watch is None and any("is live" in s for s in said)


def test_a_candidate_that_would_clear_an_object_fails_its_trial(tmp_path, shipped, monkeypatch):
    imp, per, frame, _, said = improver(tmp_path, shipped)
    v = imp.registry.add(careless(shipped))
    imp._training_on, imp._truth = 0, True
    imp._finished({"accepted": True, "reasons": ["(let through on purpose)"], "version": v})
    per.normal_table.limit = 1e9                              # even with the empty-table check out of the way
    step(imp, per, frame, 6.0)
    assert imp.trial is not None                              # one frame alone frees nothing, so it doesn't decide
    for k in (1, 2):
        step(imp, per, frame, 6 + k / 30)
    assert imp.trial is None and per.shadow_model is None and imp.registry.live == "v1"
    assert any("failed its trial" in s for s in said)


def test_a_live_model_that_turns_out_bad_is_taken_back(tmp_path, shipped):
    imp, per, frame, _, said = improver(tmp_path, shipped)
    v = imp.registry.add(careless(shipped))
    imp.registry.promote(v, "test")
    per.set_model(imp.registry.load())
    imp.watch = _Watch(v, 50, 1.0)
    per.normal_table.limit = 1e9
    for k in range(3):
        step(imp, per, frame, 6 + k / 30)
    assert imp.registry.live == "v1" and any("taken back" in s for s in said)
    assert np.allclose(per.model.nets[0][-1][1], shipped.nets[0][-1][1])


def test_with_a_real_camera_a_person_decides(tmp_path, shipped):
    """Nothing there knows the truth, so a trial couldn't notice a model that clears grey boxes."""
    imp, per, frame, _, said = improver(tmp_path, shipped)
    frame.objects = None
    step(imp, per, frame, 6.0)
    v = imp.registry.add(copy_of(shipped))
    imp._training_on = 0
    imp._finished({"accepted": True, "reasons": ["fewer false blocks"], "version": v})
    for k in range(20):
        step(imp, per, frame, 7 + k / 30)
    assert imp.registry.live == "v1" and imp.trial is None and "press U" in imp.state
    assert imp.approve() and not imp.approve()
    for k in range(6):
        step(imp, per, frame, 8 + k / 30)
    assert imp.registry.live == v


def test_one_folder_one_window(tmp_path, shipped):
    imp, per, _, _, _ = improver(tmp_path, shipped)
    with pytest.raises(InUse):
        SelfImprover(per, tmp_path)
    imp.close()
    SelfImprover(per, tmp_path).close()


def test_closing_ends_the_training_and_its_helpers(tmp_path, shipped):
    import subprocess
    import time
    imp, per, _, _, _ = improver(tmp_path, shipped, workers=2, gate_sessions=4)
    assert imp.start_cycle()
    pid, end = imp.proc.pid, time.time() + 30
    group = lambda: subprocess.run(["ps", "-o", "pid=", "-g", str(pid)], capture_output=True, text=True).stdout.split()
    while len(group()) < 3 and time.time() < end:             # until it has started its renderers
        time.sleep(0.2)
    assert len(group()) >= 3
    imp.close()
    end = time.time() + 5
    while group() and time.time() < end:
        time.sleep(0.1)
    assert not group()


def test_a_failed_or_refused_training_leaves_the_live_model(tmp_path, shipped):
    imp, per, _, _, said = improver(tmp_path, shipped)
    imp._training_on = 3
    imp._finished({"error": "MemoryError: no"})
    imp._finished({"accepted": False, "reasons": ["misses more on 'pale'"], "version": None})
    assert imp.registry.live == "v1" and per.shadow_model is None and len(said) == 2
    imp.close()
    assert SelfImprover(per, tmp_path)._trained_on == 3       # remembered: those cases don't trigger it again


def test_a_real_background_cycle(tmp_path, data, shipped):
    """Train, gate and report in a separate process, on a tiny scale."""
    import time
    from learn.improve import base_files
    tiles, calib = base_files(tmp_path)
    x, y = training_tiles(data, 60)
    np.savez(tiles, x=x.astype(np.float16), y=y.astype(np.int8), digest="test")
    data.save(calib)
    imp, per, frame, _, said = improver(tmp_path, shipped, members=1, epochs=1, gate_sessions=9, gate_frames=2, workers=2,
                                        regression=False, min_new=1)
    step(imp, per, frame, 6.0)
    assert imp.proc is not None and not imp.start_cycle()      # started by itself, one at a time
    end = time.time() + 60
    while imp.proc is not None and time.time() < end:
        time.sleep(0.1)
        imp._training()
    assert imp.last_result is not None and "error" not in imp.last_result, imp.last_result
    assert not imp.last_result["accepted"]                     # one epoch can't beat the shipped model
    assert imp.registry.live == "v1"
    imp.close()


def test_the_live_app_with_the_loop(tmp_path):
    from live.app import LiveApp, LiveSettings
    from sources.virtual import VirtualTable
    now = [100.0]
    vt = VirtualTable(Renderer(*RIG, seed=3, realism=Realism.preset("indoor")), clock=lambda: now[0])
    app = LiveApp(vt, SPEC, CAM, LiveSettings(robots=2, improve_dir=str(tmp_path)), threaded=False, clock=lambda: now[0])
    assert app.capture_reference()[0]
    assert "learned" in app.perception_options() and app.perception.model is not None
    vt.place_box(300, 200)
    for _ in range(45):
        now[0] += 1 / 30
        vt.capture()
        app.update(now[0])
    assert app.improver.collector.saved >= 1
    saved = app.improver.collector.saved
    assert app.correct((9, 1)) == "an object"                 # shown free: the person says otherwise
    assert app.improver.collector.saved > saved
    ok, why = app.capture_reference()                         # there is a box on the table
    assert not ok and "press B again" in why and app.engine.walls
    saved = app.improver.collector.saved
    assert app.capture_reference()[0] and app.improver.collector.saved == saved       # insisted: no lesson from it
    assert not app.toggle_perception("learned") and app.improver.state.startswith("model v1")
    assert app.perception.guarded_cells

    def full(*a):
        raise OSError(28, "No space left on device")
    app.toggle_perception("learned")
    app.improver.after_frame = full
    for _ in range(5):                                        # learning breaks down; seeing goes on
        now[0] += 1 / 30
        vt.capture()
        app.update(now[0])
    assert app.improver is None and app.frame_age(now[0]) < 0.1 and any("Learning is off" in line.text for line in app.log)
    app.stop()
