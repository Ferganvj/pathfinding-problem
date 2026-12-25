"""M6 with simulated robots: the protocol, the firmware's own rules, and the controller.

Every failure here must end in a safe stop, and robot bodies must never touch.
"""
import math
import random

import pytest

from engine.live import LiveEngine
from engine import deterministic_planner
from robots.firmware import FRESH_S, MAX_SPEED, Robot
from robots.fleet import ASTRAY_MM, SILENT_S, STUCK_S
from robots.links import Radio, UdpLink
from robots.protocol import MAX_BYTES, TAG, Channel, new_key
from robots.sim import Sim, random_sim


def pair(name="R1"):
    key = new_key()
    return Channel(key, name, is_robot=False), Channel(key, name, is_robot=True)


def greet(c, r):
    _, reply = r.receive(c.hello())
    c.receive(reply)
    assert r.receive(c.open_up())[0]["kind"] == "open"
    c.receive(r.send("status", state="ready", id=-1, done=True, stop=0, by=""))
    assert c.confirmed and r.open


REPORT = dict(state="moving", id=1, done=False, stop=0, by="")


# --- protocol --------------------------------------------------------------------------------------

def test_a_session_carries_messages_both_ways():
    c, r = pair()
    greet(c, r)
    m, _ = r.receive(c.send("move", id=1, x=75.0, y=25, speed=100.0))
    assert m["kind"] == "move" and m["y"] == 25.0
    m, _ = c.receive(r.send("status", **REPORT))
    assert m["state"] == "moving"


def test_forged_changed_repeated_and_reflected_messages_are_dropped():
    c, r = pair()
    greet(c, r)
    good = c.send("move", id=1, x=75.0, y=25.0, speed=100.0)
    for i in (0, 10, len(good) - 1):                         # any changed byte
        bad = bytearray(good)
        bad[i] ^= 1
        assert r.receive(bytes(bad)) == (None, None)
    assert r.receive(good)[0] and r.receive(good) == (None, None)              # once only
    late, newer = c.send("beat"), c.send("beat")
    assert r.receive(newer)[0] and r.receive(late) == (None, None)             # and in order
    assert c.receive(c.send("beat")) == (None, None)                           # not bounced back
    other = Channel(new_key(), "R1", is_robot=False)                           # another key
    assert r.receive(other.hello()) == (None, None)
    assert r.dropped == 6


def test_an_old_recording_is_useless_in_a_new_session_or_for_another_robot():
    key = new_key()
    c, r = Channel(key, "R1", False), Channel(key, "R1", True)
    greet(c, r)
    old = c.send("move", id=9, x=75.0, y=25.0, speed=100.0)
    greet(Channel(key, "R1", False), r)
    assert r.receive(old) == (None, None)
    c2, r2 = Channel(key, "R2", False), Channel(key, "R2", True)
    greet(c2, r2)
    assert r2.receive(old) == (None, None)


def test_recorded_greetings_change_nothing():
    """Not in a running session, and not while a new one is being opened."""
    key = new_key()
    old, r = Channel(key, "R1", False), Channel(key, "R1", True)
    recorded = [old.hello()]
    old.receive(r.receive(recorded[0])[1])
    recorded.append(old.open_up())
    assert r.receive(recorded[1])[0]["kind"] == "open"
    greet(c := Channel(key, "R1", False), r)
    for m in recorded:
        assert r.receive(m)[0] is None
    assert r.receive(c.send("beat"))[0]                       # the session goes on
    c2 = Channel(key, "R1", False)
    welcome = r.receive(c2.hello())[1]
    for m in recorded * 3:                                    # in the middle of the next greeting
        r.receive(m)
    c2.receive(welcome)
    assert r.receive(c2.open_up())[0]["kind"] == "open"
    lone = Channel(key, "R1", False)
    lone.hello()
    assert lone.receive(welcome) == (None, None)              # an answer to somebody else's hello


def test_signed_nonsense_is_dropped_too():
    from robots.protocol import _seal
    c, r = pair()
    greet(c, r)
    for body in ({"kind": "move", "seq": 5, "ack": 1, "id": 1, "x": "far", "y": 1.0, "speed": 1.0}, {"kind": "move", "seq": 5},
                 {"kind": "dance", "seq": 5}, {"kind": "beat"}, {"kind": "beat", "ack": 1, "seq": "5"}, {"kind": "beat", "seq": 5}, [1, 2],
                 {"kind": "move", "seq": 5, "ack": 1, "id": True, "x": 1.0, "y": 1.0, "speed": 1.0},
                 {"kind": "move", "seq": 5, "ack": 1, "id": 1, "x": float("nan"), "y": 1.0, "speed": 1.0}):
        assert r.receive(_seal(r._session, "r", "R1", body)) == (None, None), body
    assert r.receive(b"") == (None, None) and r.receive(b"x" * (MAX_BYTES + 1)) == (None, None)
    rng = random.Random(0)
    for _ in range(500):
        assert r.receive(rng.randbytes(rng.randrange(0, 200))) == (None, None)
    assert r.receive(c.send("beat"))[0]                      # still working


# --- the robot's own rules ------------------------------------------------------------------------------

def robot():
    key = new_key()
    bot, c = Robot("R1", key, (25.0, 25.0)), Channel(key, "R1", False)
    c.receive(bot.receive(c.hello(), 0.0)[0])
    bot.receive(c.open_up(), 0.0)
    drive(bot, 0.02, listen=c)
    return bot, c


def drive(bot, seconds, now=0.0, beat=None, listen=None, dt=0.01):
    """Let time pass. `listen` hears the robot's reports, `beat` also answers."""
    for k in range(int(round(seconds / dt))):
        for d in bot.tick(dt, now + k * dt):
            if beat or listen:
                (beat or listen).receive(d)
        if beat and k % 10 == 0:
            bot.receive(beat.send("beat"), now + k * dt)


GO = dict(id=1, x=75.0, y=25.0, speed=100.0)


def test_a_robot_stops_by_itself_when_the_controller_falls_silent():
    bot, c = robot()
    bot.receive(c.send("move", **{**GO, "speed": 60.0}), 0.02)
    drive(bot, 1.5, now=0.02)
    assert bot.state == "stopped" and not bot.done
    assert bot.x - 25 <= FRESH_S * 60 + 2
    at = bot.x
    drive(bot, 1.0, now=2.0, beat=c)
    assert bot.x == at                                        # being in touch again doesn't set it off
    bot.receive(c.send("move", **{**GO, "speed": 60.0}), 3.0)
    drive(bot, 1.5, now=3.0, beat=c)
    assert bot.done and abs(bot.x - 75) < 5


def test_messages_held_back_dont_keep_a_robot_going():
    """However many arrive, and in the right order: what counts is what the controller knew."""
    bot, c = robot()
    held = [c.send("move", **GO)] + [c.send("beat") for _ in range(100)]
    for k, m in enumerate(held):
        bot.receive(m, 60.0 + 0.1 * k)
        drive(bot, 0.1, now=60.0 + 0.1 * k)
    assert bot.x == 25.0
    bot.receive(c.send("estop", by="x"), 80.0)                # but stopping is right however late
    assert bot.state == "estop"


def test_a_robot_refuses_long_moves_and_keeps_its_speed_limit():
    bot, c = robot()
    bot.receive(c.send("move", id=1, x=325.0, y=25.0, speed=100.0), 0.02)
    assert bot.refused == 1 and bot.state == "ready"
    bot.receive(c.send("move", id=2, x=75.0, y=25.0, speed=9999.0), 0.02)
    drive(bot, 0.1, now=0.02)
    assert 0 < bot.x - 25 <= MAX_SPEED * 0.1 + 1


def test_a_reset_clears_only_the_stop_it_names():
    bot, c = robot()
    bot.receive(c.send("move", **GO), 0.02)
    bot.receive(c.send("estop", by="us"), 0.02)
    bot.receive(c.send("move", **GO), 0.03)
    drive(bot, 0.4, now=0.03, beat=c)
    assert bot.state == "estop" and bot.x < 27 and (bot.stop, bot.by) == (1, "us")
    bot.emergency()                                           # someone also presses the button
    bot.receive(c.send("reset", stop=2), 9.0)                 # the right number, but from long ago
    assert bot.state == "estop"
    bot.receive(c.send("reset", stop=1), 0.4)
    assert bot.state == "estop" and bot.by == ""
    c2 = Channel(bot.channel._key, "R1", False)               # not even a new controller clears it
    c2.receive(bot.receive(c2.hello(), 0.5)[0])
    bot.receive(c2.open_up(), 0.5)
    assert bot.state == "estop"
    drive(bot, 0.05, now=0.5, listen=c2)
    bot.receive(c2.send("reset", stop=2), 0.55)
    assert bot.state == "ready"


def test_a_new_session_forgets_the_old_target():
    bot, c = robot()
    bot.receive(c.send("move", **GO), 0.02)
    drive(bot, 0.1, now=0.02)
    c2 = Channel(bot.channel._key, "R1", False)
    c2.receive(bot.receive(c2.hello(), 0.12)[0])
    bot.receive(c2.open_up(), 0.12)
    at = bot.x
    drive(bot, 1.0, now=0.12, beat=c2)
    assert bot.x == at and bot.target is None


# --- the engine's side -------------------------------------------------------------------------------------

def pair_engine():
    eng = LiveEngine(3, 8, set(), {"A": (0, 1), "B": (7, 1)}, {"A": (7, 1), "B": (0, 1)},
                     planner=deterministic_planner(500), speeds={"A": 2, "B": 2})
    eng.external = {"A"}
    return eng


def test_an_external_move_ends_only_when_told():
    eng = pair_engine()
    for _ in range(20):
        eng.tick()
    assert eng.pos["A"] == (0, 1) and "A" in eng.moving
    to = eng.moving["A"][2]
    assert eng.finish_move("A") and not eng.finish_move("B")
    eng.tick()
    assert eng.pos["A"] == to


def test_a_robot_can_leave_the_plan_mid_move_and_come_back():
    eng = pair_engine()
    eng.tick()
    here, to = eng.pos["A"], eng.moving["A"][2]
    assert eng.leave("A", {here, to}) and "A" not in eng.pos and not eng.arrived
    for _ in range(60):
        eng.tick()
        assert not eng.occupied()["B"] & {here, to}
    assert eng.pos["B"] != (0, 1) and "B" in eng.temp_goals   # A is on B's goal: B waits close by
    assert not eng.join("A", eng.pos["B"])                    # taken
    assert eng.join("A", to)
    for _ in range(80):
        eng.tick()
        eng.finish_move("A")
    assert eng.arrived
    again = LiveEngine.replay(eng.to_json(), planner=deterministic_planner(500), ticks=eng.tick_no)
    assert again.pos == eng.pos and [h.moved for h in again.history] == [h.moved for h in eng.history]


@pytest.mark.parametrize("cut", ["shared", "per-robot"])
def test_robots_carry_on_once_an_impossible_situation_is_over(cut):
    """Two robots must swap in a corridor with one bay, and the bay is blocked for a while."""
    walls = {(x, 1) for x in range(7) if x != 3}
    eng = LiveEngine(2, 7, walls, {"A": (0, 0), "B": (6, 0)}, {"A": (6, 0), "B": (0, 0)},
                     planner=deterministic_planner(2000), horizon=2, cut=cut)
    for t in range(80):
        eng.set_obstacles([(3, 1)] if 2 <= t < 9 else [])
        eng.tick()
    assert eng.arrived


def test_a_robot_coming_back_onto_somebodys_route_isnt_driven_into():
    eng = LiveEngine(3, 9, set(), {"A": (0, 0), "B": (8, 1)}, {"A": (8, 0), "B": (0, 1)},
                     planner=deterministic_planner(500), speeds={"A": 2, "B": 2}, horizon=2, cut="per-robot")
    eng.leave("A", {(0, 0)})
    for _ in range(3):
        eng.tick()                                            # B is on its way along the middle row
    route = eng.plan_paths["B"]
    ahead = route[eng.progress["B"] + 2]                      # inside what B would commit to while planning
    assert eng.join("A", ahead)                               # someone has put A down there
    for _ in range(80):
        eng.tick()
        cells = [c for o in eng.occupied().values() for c in o]
        assert len(cells) == len(set(cells))
    assert eng.arrived and eng.watchdog_trips == 0


def test_a_robot_behind_one_that_leaves_carries_on():
    """B was to follow A through a cell; A is taken out before it got there, and isn't on B's way."""
    eng = LiveEngine(4, 8, set(), {"A": (2, 0), "B": (0, 0)}, {"A": (2, 3), "B": (7, 0)},
                     planner=deterministic_planner(500), speeds={"A": 2, "B": 1})
    eng.external = {"A"}
    for _ in range(6):                                        # A starts to move out of B's way, and is then seen there
        eng.tick()
    assert "A" in eng.moving and eng.pos["B"] == (1, 0)
    eng.leave("A", {(2, 1), (2, 2)})
    for _ in range(12):
        eng.tick()
    assert eng.pos["B"] == (7, 0)


def test_robots_told_to_stand_still_do_so_until_told_otherwise():
    eng = pair_engine()
    eng.halt(["B"])
    for _ in range(10):
        eng.tick()
    assert eng.pos["B"] == (7, 1) and "B" not in eng.moving
    eng.halt([])
    eng.tick()
    assert "B" in eng.moving


# --- everything together ------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(12))
def test_robots_arrive_over_a_bad_radio_without_touching(seed):
    sim = random_sim(4 + seed % 5, seed, radio=Radio(loss=0.2, delay_s=(0.005, 0.12), repeat=0.1, seed=seed))
    assert sim.run(120, until=lambda: sim.arrived), (sim.engine.pos, sim.said)
    assert sim.closest > 5 and not sim.fleet.stopped and sim.engine.watchdog_trips == 0


def test_nobody_moves_into_a_robot_that_is_seen_but_not_connected():
    """At the start, one robot connects later than the others and stands in their way."""
    sim = Sim({"R1": (0, 3), "R2": (1, 3)}, {"R1": (6, 3), "R2": (1, 6)})
    sim.radio.cut.add("R2")
    assert sim.run(30, until=lambda: math.dist((sim.robots["R1"].x, sim.robots["R1"].y), sim.centre((6, 3))) < 6)
    assert sim.closest > 5
    sim.radio.cut.clear()
    assert sim.run(30, until=lambda: sim.arrived)


def busy(seed=3, n=6, **kw):
    sim = random_sim(n, seed, **kw)
    assert sim.run(20, until=lambda: len(sim.moving()) >= 3)
    return sim


def standing_still(sim, seconds=1.0):
    before = {r: (b.x, b.y) for r, b in sim.robots.items()}
    sim.run(seconds)
    return all(math.dist(before[r], (b.x, b.y)) < 0.5 for r, b in sim.robots.items())


def stop_distance(sim, seconds):
    before = {r: (b.x, b.y) for r, b in sim.robots.items()}
    sim.run(seconds)
    return max(math.dist(before[r], (b.x, b.y)) for r, b in sim.robots.items())


def test_a_restarted_controller_finds_the_robots_where_they_are():
    """It crashes with robots between cells, and remembers nothing."""
    sim = busy()
    sim.controller_on = False
    assert stop_distance(sim, 0.8) < sim.cell and not sim.moving() and standing_still(sim)
    assert any(min(abs(b.x % 50 - 25), abs(b.y % 50 - 25)) < 3 < max(abs(b.x % 50 - 25), abs(b.y % 50 - 25))
               for b in sim.robots.values()), "nobody was between cells: the test would prove nothing"
    sim.new_controller()
    sim.controller_on = True
    assert sim.run(120, until=lambda: sim.arrived) and sim.closest > 5 and not sim.fleet.stopped


def test_others_drive_around_a_robot_that_doesnt_answer():
    sim = Sim({"R1": (3, 3), "R2": (0, 3)}, {"R1": (11, 3), "R2": (10, 3)})
    assert sim.run(20, until=lambda: sim.robots["R1"].x > 260)
    sim.radio.cut.add("R1")
    sim.run(0.8)
    where = sim.robots["R1"].x, sim.robots["R1"].y
    assert sim.run(40, until=lambda: math.dist((sim.robots["R2"].x, sim.robots["R2"].y), sim.centre((10, 3))) < 6)
    assert math.dist(where, (sim.robots["R1"].x, sim.robots["R1"].y)) < 0.5 and sim.closest > 5
    assert sim.fleet.status("R1", sim.now) == "no answer" and not sim.fleet.stopped
    sim.radio.cut.clear()
    assert sim.run(60, until=lambda: sim.arrived) and sim.closest > 5


def test_two_faults_at_once_dont_stop_the_rest():
    sim = Sim({"R1": (0, 0), "R2": (0, 5), "R3": (11, 7)}, {"R1": (11, 0), "R2": (11, 5), "R3": (1, 7)})
    assert sim.run(20, until=lambda: 170 < sim.robots["R1"].x < 190)
    sim.radio.cut.add("R1")                                   # one dies half-way through a move ...
    sim.walls.add(sim.engine.moving["R2"][2] if "R2" in sim.engine.moving else (5, 5))     # ... one finds a box
    assert sim.run(60, until=lambda: all(math.dist((sim.robots[r].x, sim.robots[r].y), sim.centre(sim.goals[r])) < 6
                                         for r in ("R2", "R3")))
    assert sim.closest > 5


@pytest.mark.parametrize("fault", ["camera off", "table lost"])
def test_every_robot_holds_without_a_picture_and_carries_on_after(fault):
    sim = busy()
    if fault == "camera off":
        sim.camera_on = False
    else:
        sim.table_seen = False
    sim.run(0.75)                                             # stale after 0.4 s, plus camera and radio delay
    assert not sim.moving(), "still driving blind"
    assert any("no picture" in sim.fleet.status(r, sim.now) for r in sim.robots) and standing_still(sim)
    sim.camera_on = sim.table_seen = True
    assert sim.run(120, until=lambda: sim.arrived) and sim.closest > 5 and not sim.fleet.stopped


def test_a_robot_whose_marker_is_hidden_holds_mid_move():
    sim = Sim({"R1": (0, 3)}, {"R1": (9, 3)})
    assert sim.run(10, until=lambda: 176 < sim.robots["R1"].x < 180)
    sim.hidden.add("R1")
    sim.hidden_is_floor = True                                # only the marker is gone: the cells look free
    sim.run(0.6)
    at = sim.robots["R1"].x
    assert at < 222 and standing_still(sim, 3) and sim.robots["R1"].state == "held"
    sim.hidden.clear()
    assert sim.run(60, until=lambda: sim.arrived)


def test_a_robot_that_goes_far_astray_stops_everyone_until_reset():
    sim = busy()
    r = sim.moving()[0]
    a, b = sim.engine.pos[r], sim.engine.moving[r][2]
    sim.robots[r].astray = (0.0, 100.0) if a[1] == b[1] else (100.0, 0.0)
    before = sim.robots[r].x, sim.robots[r].y
    assert sim.run(3, until=lambda: bool(sim.fleet.stopped)) and r in sim.fleet.stopped
    assert math.dist(before, (sim.robots[r].x, sim.robots[r].y)) < ASTRAY_MM + 31      # 100 mm/s, seen 0.1 s late, and three times
    sim.run(0.5)
    assert not sim.moving() and standing_still(sim)
    sim.robots[r].astray = None
    sim.fleet.reset()                                         # nobody puts it back: it is found where it is
    assert sim.run(120, until=lambda: sim.arrived)


@pytest.mark.parametrize("off", [8, 12, 18, 22])
def test_a_robot_off_its_centre_gets_room_and_goes_back(off):
    """Parked in one row and pushed towards the next, just as another robot drives by there."""
    sim = Sim({"R1": (5, 3), "R2": (0, 4)}, {"R1": (5, 3), "R2": (11, 4)})
    assert sim.run(5, until=lambda: sim.robots["R2"].x > 60)
    sim.robots["R1"].y += off
    assert sim.run(40, until=lambda: sim.arrived)
    assert sim.closest > 5 and abs(sim.robots["R1"].y - 175) < 4 and not sim.fleet.stopped


def test_a_robot_moved_by_hand_during_a_stop_carries_on_from_there():
    sim = busy()
    sim.fleet.estop()
    sim.run(0.5)
    taken = set().union(*sim.engine.occupied().values()) | sim.walls
    r = next(iter(sim.robots))
    x, y = next((x, y) for x in range(12) for y in range(8) if all((x + i, y + j) not in taken for i in (-1, 0, 1) for j in (-1, 0, 1)))
    sim.robots[r].x, sim.robots[r].y = sim.centre((x, y))
    sim.run(0.5)
    sim.fleet.reset()
    assert sim.run(120, until=lambda: sim.arrived) and not sim.fleet.stopped and sim.closest > 5


# --- emergency stops ---

def test_the_emergency_stop_gets_through_a_bad_radio():
    sim = busy(radio=Radio(loss=0.4, seed=1))
    sim.fleet.estop()
    sim.run(0.6)
    assert not sim.moving()
    sim.run(4)                                                # also those that were still connecting
    assert all(b.state == "estop" for b in sim.robots.values()) and standing_still(sim)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("wait", [0.02, 0.1, 0.4])
def test_a_reset_soon_after_a_stop_sticks(wait, seed):
    sim = busy(radio=Radio(loss=0.2, delay_s=(0.005, 0.1), seed=seed))
    sim.fleet.estop()
    sim.run(wait)
    sim.fleet.reset()
    sim.run(3)
    assert not sim.fleet.stopped and all(b.state != "estop" for b in sim.robots.values())


def test_a_button_on_one_robot_stops_them_all_until_someone_resets():
    sim = busy()
    sim.robots[sim.moving()[0]].emergency()
    sim.run(0.8)
    assert "reports an emergency stop" in sim.fleet.stopped and not sim.moving()
    sim.new_controller()                                      # restarting the program doesn't clear it
    sim.run(3)
    assert sim.fleet.stopped and not sim.moving()
    sim.fleet.reset()
    assert sim.run(120, until=lambda: sim.arrived) and sim.closest > 5


@pytest.mark.parametrize("seed", range(10))
def test_a_reset_never_clears_a_button_pressed_later(seed):
    """Pressed just after a reset, with messages getting lost, or on a robot nobody could reach."""
    sim = busy(radio=Radio(loss=0.2, delay_s=(0.005, 0.08), seed=seed), seed=seed)
    r = sorted(sim.robots)[0]
    if seed % 2:
        sim.radio.cut.add(r)
        sim.run(0.5)
    sim.fleet.estop()
    sim.run(0.5)
    sim.fleet.reset()
    sim.run(0.03 * seed)
    sim.robots[r].emergency()
    sim.radio.cut.clear()
    at = sim.robots[r].x, sim.robots[r].y
    sim.run(6)
    assert sim.robots[r].state == "estop" and math.dist(at, (sim.robots[r].x, sim.robots[r].y)) < 0.5
    assert sim.fleet.stopped


@pytest.mark.parametrize("seed", range(24))
def test_random_faults_on_top_of_each_other(seed):
    """Whatever happens, no two robots touch, and once all is well again everyone arrives."""
    rng = random.Random(seed)
    sim = random_sim(rng.randint(3, 8), seed, fps=rng.choice([20, 10]),
                     radio=Radio(loss=rng.choice([0, 0.1, 0.3]), delay_s=(0.005, rng.choice([0.03, 0.12])), repeat=0.1, seed=seed))
    for _ in range(rng.randint(3, 8)):
        sim.run(rng.uniform(0.1, 2.5))
        r, k = rng.choice(sorted(sim.robots)), rng.randrange(9)
        if k == 0:
            sim.radio.cut.add(r)
        elif k == 1:
            sim.hidden.add(r)
        elif k == 2:
            sim.camera_on = False
            sim.run(rng.uniform(0.2, 2))
            sim.camera_on = True
        elif k == 3:
            sim.controller_on = False
            sim.run(rng.uniform(0.2, 2))
            sim.new_controller()
            sim.controller_on = True
        elif k == 4:
            sim.fleet.estop()
            sim.run(rng.uniform(0.01, 1))
            sim.fleet.reset()
        elif k == 5:
            sim.robots[r].emergency()
            sim.run(rng.uniform(0.3, 1.5))
            sim.fleet.reset()
        elif k == 6:
            sim.robots[r].jammed = True
        elif k == 7:
            sim.table_seen = False
            sim.run(rng.uniform(0.2, 2))
            sim.table_seen = True
        if rng.random() < 0.4:
            sim.radio.cut.clear()
            sim.hidden.clear()
        assert sim.closest > 4
    sim.radio.cut.clear()
    sim.hidden.clear()
    for b in sim.robots.values():
        b.jammed = False
    sim.run(3)
    if sim.fleet.stopped:
        sim.fleet.reset()
    assert sim.run(150, until=lambda: sim.arrived), (sim.said[-5:], sim.engine.out)
    assert sim.closest > 4 and not sim.fleet.stopped


# --- things in the way ---

def test_a_jammed_robot_is_driven_around_and_picked_up_again():
    sim = Sim({"R1": (3, 3), "R2": (0, 3)}, {"R1": (11, 3), "R2": (10, 3)})
    assert sim.run(20, until=lambda: sim.robots["R1"].x > 260)
    sim.robots["R1"].jammed = True
    there = lambda r: math.dist((sim.robots[r].x, sim.robots[r].y), sim.centre(sim.goals[r])) < 6
    assert sim.run(STUCK_S + 30, until=lambda: there("R2")) and sim.closest > 5 and not sim.fleet.stopped
    sim.robots["R1"].jammed = False
    assert sim.run(60, until=lambda: sim.arrived)


def before_a_box():
    sim = Sim({"R1": (0, 3)}, {"R1": (9, 3)})
    assert sim.run(10, until=lambda: sim.engine.pos.get("R1") == (3, 3) and "R1" in sim.engine.moving
                   and 176 < sim.robots["R1"].x < 180)
    return sim, sim.engine.moving["R1"][2]


def test_a_box_in_the_cell_ahead_makes_a_robot_hold_turn_back_and_go_round():
    sim, box = before_a_box()
    sim.walls.add(box)
    bot, inside = sim.robots["R1"], []
    sim.run(6, each=lambda: inside.append(int(bot.x // 50) == box[0] and int(bot.y // 50) == box[1]))
    assert not any(inside) and any("is blocked" in s for s in sim.said)
    assert sim.run(60, until=lambda: sim.arrived)


def test_a_robot_turning_back_takes_whichever_way_is_free():
    """The box moves from the cell ahead to the cell behind."""
    sim, box = before_a_box()
    sim.walls.add(box)
    assert sim.run(5, until=lambda: "R1" in sim.engine.out)
    sim.walls = {(3, 3)}
    assert sim.run(60, until=lambda: sim.arrived)


class Deaf:
    """An engine's side of a fleet, to watch what the fleet decides a finished move is."""

    def __init__(self):
        from robots.fleet import Fleet
        self.eng = LiveEngine(3, 6, set(), {"R1": (0, 1)}, {"R1": (5, 1)}, planner=deterministic_planner(200), speeds={"R1": 3})
        self.fleet = Fleet(self.eng, {"R1": new_key()}, {"R1": 10}, lambda r, d: None)
        u = self.u = self.fleet.units["R1"]
        u.channel._session, u.channel.confirmed = b"k" * 32, True
        self.now = 0.0

    def step(self, xy, done):
        import numpy as np
        from world import FREE, RobotSeen, Snapshot
        self.now += 0.1
        s = Snapshot(self.now, 0, np.full((3, 6), FREE, np.uint8), robots={10: RobotSeen((0, 0), xy)})
        self.u.heard, self.u.state = self.now, "ready"
        self.u.reported = (self.u.move[0] if self.u.move else -1, done)
        self.eng.tick()
        self.fleet.see(s, self.now)
        self.fleet.update(self.now)


def test_a_move_ends_only_when_robot_and_camera_agree():
    f = Deaf()
    for _ in range(6):
        f.step((25.0, 75.0), True)
    assert f.eng.moving["R1"][2] == (1, 1)
    for _ in range(10):
        f.step((25.0, 75.0), True)                            # the robot says so, the camera doesn't
    assert f.eng.pos["R1"] == (0, 1)
    for _ in range(10):
        f.step((75.0, 75.0), False)                           # the camera says so, the robot doesn't
    assert f.eng.pos["R1"] == (0, 1)
    f.step((75.0, 75.0), True)
    f.step((75.0, 75.0), True)
    assert f.eng.pos["R1"] == (1, 1)


def test_no_robot_is_sent_where_another_is_seen():
    """Even if the engine thinks the cell is free, because it has lost count somehow."""
    from robots.fleet import Fleet
    sent = []
    eng = LiveEngine(3, 6, set(), {"R1": (0, 1), "R2": (5, 2)}, {"R1": (5, 1), "R2": (5, 2)}, planner=deterministic_planner(200))
    fleet = Fleet(eng, {r: new_key() for r in ("R1", "R2")}, {"R1": 10, "R2": 11}, lambda r, d: sent.append(r))
    import numpy as np
    from world import FREE, RobotSeen, Snapshot
    for u in fleet.units.values():
        u.channel._session, u.channel.confirmed = b"k" * 32, True
    now = 0.0

    def step(second):
        nonlocal now
        now += 0.1
        for u in fleet.units.values():
            u.heard, u.state = now, "ready"
        fleet.see(Snapshot(now, 0, np.full((3, 6), FREE, np.uint8),
                           robots={10: RobotSeen((0, 1), (25.0, 75.0)), 11: RobotSeen((0, 0), second)}), now)
        fleet.update(now)
        eng.tick()
    for _ in range(8):
        step((275.0, 125.0))
    to = eng.moving["R1"][2]
    fleet._judge = lambda *a: None                            # the fleet's own bookkeeping switched off
    for _ in range(3):
        step(fleet._centre(to))
    assert fleet.units["R1"].hold == "a robot is in the way"


def test_a_robot_under_a_hand_stays_put_with_a_slow_camera():
    for fps in (20, 8, 5):
        sim = Sim({"R1": (6, 3)}, {"R1": (6, 3)}, fps=fps)
        assert sim.run(5, until=lambda: sim.arrived)
        sim.hidden.add("R1")
        sim.run(0.5)
        sim.goals["R1"] = (11, 3)
        sim.engine.set_goal("R1", (11, 3))
        at = sim.robots["R1"].x
        sim.run(4)
        assert abs(sim.robots["R1"].x - at) < 1, fps
        sim.hidden.clear()
        assert sim.run(30, until=lambda: sim.arrived), fps


def test_an_eavesdropper_gains_nothing():
    """Everything ever sent is played back at the robots, while they work and while they connect."""
    sim = random_sim(4, 3)
    recorded = []
    sim.run(3)
    recorded += [(r, d) for to, r, d in sim.radio.heard if to == "robot"]
    sim.new_controller()
    rng = random.Random(2)

    def attack():
        if rng.random() < 0.5:
            _, d = rng.choice(recorded)
            who = rng.choice(sorted(sim.robots))
            for reply in sim.robots[who].receive(d, sim.now):
                sim.radio.send("controller", who, reply, sim.now)
    assert sim.run(120, until=lambda: sim.arrived, each=attack), (sim.said, sim.engine.out)
    assert sim.closest > 5 and not sim.fleet.stopped


def test_over_real_udp_sockets():
    from robots.protocol import new_key
    key = new_key()
    bot = Robot("R1", key, (25.0, 25.0))
    base, there = UdpLink(), UdpLink()
    base.peers["R1"], there.peers["base"] = there.address, base.address
    c = Channel(key, "R1", False)
    import time

    def turn(now):
        time.sleep(0.002)
        for _, d in there.poll():
            for reply in bot.receive(d, now):
                there.send("base", reply)
        time.sleep(0.002)
        return [c.receive(d)[0] for who, d in base.poll() if base.name_of(who) == "R1"]
    try:
        base.send("R1", c.hello())
        turn(0.0)
        base.send("R1", c.open_up())
        turn(0.0)
        for d in bot.tick(0.01, 0.0):
            there.send("base", d)
        turn(0.0)
        assert c.confirmed
        base.send("R1", c.send("move", id=1, x=75.0, y=25.0, speed=100.0))
        turn(0.0)
        assert bot.state == "moving"
    finally:
        base.close()
        there.close()


def test_the_whole_chain_with_rendered_frames():
    """Robots → rendered camera → perception with the learned model → engine → radio → robots."""
    sim = Sim({"R1": (1, 1), "R2": (10, 6), "R3": (1, 6)}, {"R1": (7, 4), "R2": (7, 1), "R3": (4, 6)}, walls={(4, 3)},
              camera="rendered", fps=8, camera_delay_s=0.05)
    assert sim.run(30, until=lambda: sim.arrived), (sim.engine.pos, sim.said, sim.engine.walls)
    assert sim.closest > 5 and not sim.fleet.stopped and (4, 3) in sim.engine.walls
