"""M6 with simulated robots: the protocol, the firmware's own rules, and the controller.

Every failure here must end in a safe stop, and robot bodies must never touch.
"""
import math
import random

import pytest

from engine.live import LiveEngine
from engine import deterministic_planner
from robots.firmware import HEARTBEAT_S, MAX_SPEED, Robot
from robots.links import Radio, UdpLink
from robots.protocol import MAX_BYTES, TAG, Channel, new_key
from robots.sim import Sim, random_sim


def pair(name="R1"):
    key = new_key()
    return Channel(key, name, is_robot=False), Channel(key, name, is_robot=True)


def greet(c, r):
    _, reply = r.receive(c.hello())
    c.receive(reply)
    assert r.receive(c.send("beat"))[0]["new"]
    assert c.open and r.open


# --- protocol --------------------------------------------------------------------------------------

def test_a_session_carries_messages_both_ways():
    c, r = pair()
    greet(c, r)
    m, _ = r.receive(c.send("move", id=1, x=75.0, y=25, speed=100.0))
    assert m["kind"] == "move" and m["y"] == 25.0
    m, _ = c.receive(r.send("status", state="moving", id=1, done=False))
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
    hello = Channel(key, "R1", False).hello()                 # recorded, or cut off half-way
    c, r = Channel(key, "R1", False), Channel(key, "R1", True)
    greet(c, r)
    assert r.receive(hello)[1] and r.receive(c.send("beat"))[0]      # answered, but the session goes on
    c2, r2 = Channel(key, "R2", False), Channel(key, "R2", True)
    greet(c2, r2)
    assert r2.receive(old) == (None, None)


def test_signed_nonsense_is_dropped_too():
    from robots.protocol import _seal
    c, r = pair()
    greet(c, r)
    for body in ({"kind": "move", "seq": 5, "id": 1, "x": "far", "y": 1.0, "speed": 1.0}, {"kind": "move", "seq": 5},
                 {"kind": "dance", "seq": 5}, {"kind": "beat"}, {"kind": "beat", "seq": "5"}, [1, 2],
                 {"kind": "move", "seq": 5, "id": True, "x": 1.0, "y": 1.0, "speed": 1.0},
                 {"kind": "move", "seq": 5, "id": 1, "x": float("nan"), "y": 1.0, "speed": 1.0}):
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
    for d in bot.receive(c.hello(), 0.0):
        c.receive(d)
    bot.receive(c.send("beat"), 0.0)
    return bot, c


def drive(bot, seconds, now=0.0, beat=None, dt=0.01):
    for k in range(int(round(seconds / dt))):
        if beat and k % 10 == 0:
            bot.receive(beat.send("beat"), now + k * dt)
        bot.tick(dt, now + k * dt)


def test_a_robot_stops_by_itself_when_the_heartbeat_stops():
    bot, c = robot()
    bot.receive(c.send("move", id=1, x=75.0, y=25.0, speed=100.0), 0.0)
    drive(bot, 1.0)
    assert bot.state == "stopped" and not bot.done
    assert bot.x - 25 <= HEARTBEAT_S * 100 + 2                # well within a cell
    at = bot.x
    drive(bot, 1.0, now=1.0, beat=c)
    assert bot.x == at                                        # heartbeats alone don't set it off again
    bot.receive(c.send("move", id=1, x=75.0, y=25.0, speed=100.0), 2.0)
    drive(bot, 1.0, now=2.0, beat=c)
    assert bot.done and abs(bot.x - 75) < 5


def test_a_robot_refuses_long_moves_and_keeps_its_speed_limit():
    bot, c = robot()
    bot.receive(c.send("move", id=1, x=325.0, y=25.0, speed=100.0), 0.0)
    assert bot.refused == 1 and bot.state == "ready"
    bot.receive(c.send("move", id=2, x=75.0, y=25.0, speed=9999.0), 0.0)
    drive(bot, 0.1)
    assert bot.x - 25 <= MAX_SPEED * 0.1 + 1


def test_an_emergency_stop_stays_until_reset():
    bot, c = robot()
    bot.receive(c.send("move", id=1, x=75.0, y=25.0, speed=100.0), 0.0)
    bot.receive(c.send("estop"), 0.0)
    bot.receive(c.send("move", id=2, x=75.0, y=25.0, speed=100.0), 0.0)
    drive(bot, 0.5, beat=c)
    assert bot.state == "estop" and bot.x == 25
    c2 = Channel(bot.channel._key, "R1", False)               # not even a new controller clears it
    for d in bot.receive(c2.hello(), 0.5):
        c2.receive(d)
    assert bot.state == "estop"
    bot.receive(c2.send("reset"), 0.6)
    assert bot.state == "ready"


# --- the engine's side -------------------------------------------------------------------------------------

def test_an_external_move_ends_only_when_told_and_replays():
    eng = LiveEngine(3, 6, set(), {"A": (0, 0), "B": (0, 2)}, {"A": (3, 0), "B": (3, 2)},
                     planner=deterministic_planner(500), speeds={"A": 2, "B": 2})
    eng.external = {"A"}
    for _ in range(20):
        eng.tick()
    assert eng.pos["A"] == (0, 0) and eng.moving["A"][2] == (1, 0) and eng.pos["B"] == (3, 2)
    assert eng.finish_move("A") and not eng.finish_move("B")
    eng.tick()
    assert eng.pos["A"] == (1, 0)
    assert eng.cancel_move("A") and "A" not in eng.moving
    for _ in range(20):
        eng.tick()
        if "A" in eng.moving:
            eng.finish_move("A")
    eng.tick()
    assert eng.arrived
    again = LiveEngine.replay(eng.to_json(), planner=deterministic_planner(500), ticks=eng.tick_no)
    assert again.pos == eng.pos and [h.moved for h in again.history] == [h.moved for h in eng.history]


# --- everything together ------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(12))
def test_robots_arrive_over_a_bad_radio_without_touching(seed):
    sim = random_sim(4 + seed % 5, seed, radio=Radio(loss=0.2, delay_s=(0.005, 0.12), repeat=0.1, seed=seed))
    assert sim.run(120, until=lambda: sim.arrived), (sim.engine.pos, sim.said)
    assert sim.closest > 5 and not sim.fleet.stopped and sim.engine.watchdog_trips == 0


def busy(seed=3, n=6, **kw):
    sim = random_sim(n, seed, **kw)
    assert sim.run(20, until=lambda: len(sim.moving()) >= 3)
    return sim


def standing_still(sim, seconds=1.0):
    before = {r: (b.x, b.y) for r, b in sim.robots.items()}
    sim.run(seconds)
    return all(math.dist(before[r], (b.x, b.y)) < 0.5 for r, b in sim.robots.items())


def test_every_robot_stops_when_the_controller_dies_and_carries_on_with_a_new_one():
    sim = busy()
    before = {r: (b.x, b.y) for r, b in sim.robots.items()}
    sim.controller_on = False
    sim.run(0.6)
    assert all(math.dist(before[r], (b.x, b.y)) < sim.cell for r, b in sim.robots.items())
    assert not sim.moving() and standing_still(sim)
    sim.new_controller()
    sim.controller_on = True
    assert sim.run(120, until=lambda: sim.arrived) and sim.closest > 5


def test_a_robot_nobody_can_reach_stops_and_the_others_carry_on():
    sim = busy()
    gone = sim.moving()[0]
    sim.radio.cut.add(gone)
    sim.run(0.6)
    where = (sim.robots[gone].x, sim.robots[gone].y)
    others = [r for r in sim.robots if r != gone]
    sim.run(25)
    assert math.dist(where, (sim.robots[gone].x, sim.robots[gone].y)) < 0.5
    assert sim.fleet.status(gone, sim.now) == "no answer" and not sim.fleet.stopped
    assert sum(sim.engine.pos[r] == sim.engine.goals[r] for r in others) >= 3 and sim.closest > 5
    sim.radio.cut.clear()
    assert sim.run(120, until=lambda: sim.arrived) and sim.closest > 5


@pytest.mark.parametrize("fault", ["camera off", "table lost"])
def test_every_robot_holds_without_a_picture_and_carries_on_after(fault):
    sim = busy()
    if fault == "camera off":
        sim.camera_on = False
    else:
        sim.table_seen = False
    sim.run(1.0)
    assert not sim.moving() and standing_still(sim)
    sim.camera_on = sim.table_seen = True
    assert sim.run(120, until=lambda: sim.arrived) and sim.closest > 5 and not sim.fleet.stopped


def test_a_robot_whose_marker_is_hidden_holds():
    sim = busy()
    r = sim.moving()[0]
    sim.hidden.add(r)
    sim.run(0.8)
    at = sim.robots[r].x, sim.robots[r].y
    sim.run(3)
    assert math.dist(at, (sim.robots[r].x, sim.robots[r].y)) < 0.5
    sim.hidden.clear()
    assert sim.run(120, until=lambda: sim.arrived) and sim.closest > 5


def test_a_robot_that_goes_astray_stops_everyone_until_reset():
    sim = busy()
    r = sim.moving()[0]
    a, b = sim.engine.pos[r], sim.engine.moving[r][2]
    side = (0.0, 100.0) if a[1] == b[1] else (100.0, 0.0)
    sim.robots[r].astray = side
    assert sim.run(3, until=lambda: bool(sim.fleet.stopped))
    assert r in sim.fleet.stopped
    sim.run(0.5)
    assert not sim.moving() and standing_still(sim) and sim.closest > 0
    sim.robots[r].astray = None
    sim.robots[r].x, sim.robots[r].y = sim.centre(a)          # someone puts it back
    sim.run(0.5)
    sim.fleet.reset()
    assert sim.run(120, until=lambda: sim.arrived)


def test_the_emergency_stop_gets_through_a_bad_radio():
    sim = busy(radio=Radio(loss=0.5, seed=1))
    sim.fleet.estop()
    sim.run(1.0)
    assert all(b.state == ("estop" if b.channel.open else "stopped") for b in sim.robots.values()) and standing_still(sim)
    assert sum(b.state == "estop" for b in sim.robots.values()) >= 3


def test_a_button_on_one_robot_stops_them_all():
    sim = busy()
    sim.robots[sim.moving()[0]].state = "estop"
    sim.run(0.5)
    assert "reports an emergency stop" in sim.fleet.stopped and not sim.moving()
    sim.new_controller()                                      # restarting the program doesn't clear it
    sim.run(3)
    assert sim.fleet.stopped and not sim.moving()
    sim.fleet.reset()
    assert sim.run(120, until=lambda: sim.arrived) and sim.closest > 5


def test_a_jammed_robot_is_waited_for():
    sim = busy()
    r = sim.moving()[0]
    sim.robots[r].jammed = True
    sim.run(15)
    assert r in sim.engine.moving and sim.closest > 5 and not sim.fleet.stopped
    sim.robots[r].jammed = False
    assert sim.run(120, until=lambda: sim.arrived)


def test_a_box_in_the_cell_ahead_makes_a_robot_hold_turn_back_and_go_round():
    sim = Sim({"R1": (0, 3)}, {"R1": (9, 3)})
    assert sim.run(10, until=lambda: sim.engine.pos["R1"] == (3, 3) and "R1" in sim.engine.moving
                   and sim.robots["R1"].x < 180)
    box = sim.engine.moving["R1"][2]
    sim.walls.add(box)
    entered = []
    inside = lambda b: int(b.x // 50) == box[0] and int(b.y // 50) == box[1]
    sim.run(4, each=lambda: entered.append(inside(sim.robots["R1"])))
    assert not any(entered) and sim.fleet.turned_back == 1 and any("turned back" in s for s in sim.said)
    assert sim.run(60, until=lambda: sim.arrived)


def test_an_eavesdropper_gains_nothing():
    """Everything ever sent is played back at the robots, while they work."""
    sim = busy(n=4)
    rng = random.Random(2)

    def attack():
        if rng.random() < 0.5:
            to, r, data = rng.choice(sim.radio.heard)
            who = rng.choice(sorted(sim.robots))
            for d in sim.robots[who].receive(data, sim.now):   # answers to old greetings go nowhere useful
                sim.fleet.receive(who, d, sim.now)
    sim.run(5, each=attack)
    assert sim.closest > 5 and not sim.fleet.stopped
    assert sim.run(200, until=lambda: sim.arrived) and sim.closest > 5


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
        assert c.open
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
    assert sim.run(25, until=lambda: sim.arrived), (sim.engine.pos, sim.said, sim.engine.walls)
    assert sim.closest > 5 and not sim.fleet.stopped and (4, 3) in sim.engine.walls
