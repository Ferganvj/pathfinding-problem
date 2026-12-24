"""The controller's side: the engine's moves become commands, and what the camera sees decides.

The engine works as before; its moves for these robots just don't end by the clock.
A move is finished only when the robot says so *and* the camera sees its marker in the
new cell. Until then the engine keeps both cells for it and nobody else enters them.

Each robot is told to hold, in the middle of a move if need be, while
- the camera is stale or has lost the table,
- its marker can't be seen, or
- something is in the cell it is entering. If that is still there after
  `TURN_BACK_S`, the robot goes back to the cell it came from and the engine plans anew.

Everything stops, until someone resets it, when
- a robot is seen away from the line it was sent along,
- a robot reports an emergency stop that wasn't ordered here (a button on it, say), or
- `estop()` is called.

No answer from a robot isn't an emergency: without heartbeats it stops by itself, its
cells stay taken, and the others plan around it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from world import BLOCKED, FREE, Snapshot

from .protocol import Channel

Cell = Tuple[int, int]
BEAT_S, HELLO_S, REPEAT_S = 0.1, 0.5, 0.25
STALE_S = 0.4                              # no healthy picture for this long: hold everyone
UNSEEN_S = 0.3                             # nor this robot's marker: hold it
SILENT_S = 0.5                             # nothing heard from a robot: report it
TURN_BACK_S = 1.5
AT_CELL_MM = 12.0                          # this close to the centre counts as there
ASTRAY_MM = 25.0                           # this far off its line is wrong


@dataclass
class _Unit:
    channel: Channel
    marker: int
    heard: float = -1e9
    beat: float = -1e9
    sent: float = -1e9
    hello: float = -1e9
    seen: float = -1e9
    xy: Optional[Tuple[float, float]] = None
    move: Optional[Tuple[int, Cell, Cell]] = None            # (id, from, to)
    back: bool = False                                       # on its way back to `from`
    reported: Tuple[int, bool] = (-1, True)                  # (move id, done) as the robot says
    state: str = "unknown"
    hold: str = ""
    blocked_since: Optional[float] = None


class Fleet:
    def __init__(self, engine, keys: Dict[str, bytes], markers: Dict[str, int], send: Callable[[str, bytes], None],
                 cell_mm: float = 50.0, speed: float = 100.0, say: Callable[[str], None] = lambda text: None):
        self.engine, self.cell_mm, self.speed, self._send, self.say = engine, cell_mm, speed, send, say
        self.units = {r: _Unit(Channel(keys[r], r, is_robot=False), markers[r]) for r in keys}
        engine.external = set(keys)
        self.snapshot: Optional[Snapshot] = None
        self._healthy = -1e9
        self._next_id = 0
        self.stopped = ""                                    # why everything is stopped, or ""
        self.turned_back = 0
        self._resetting: set = set()                         # robots that haven't confirmed a reset yet

    # --- outside -------------------------------------------------------------------------------------

    def estop(self, why: str = "emergency stop") -> None:
        if not self.stopped:
            self.stopped = why
            self.say(f"ALL STOPPED: {why}")
        for r, u in self.units.items():
            if u.channel.open:
                self._send(r, u.channel.send("estop"))

    def reset(self) -> None:
        """After someone has looked. Robots carry on from where they are seen."""
        self.stopped = ""
        self._resetting = set(self.units)                    # said again until each robot confirms
        for u in self.units.values():
            u.sent = u.beat = -1e9
        self.say("Reset: carrying on")

    def receive(self, robot: str, data: bytes, now: float) -> None:
        u = self.units.get(robot)
        if u is None:
            return
        m, _ = u.channel.receive(data)
        if m is None:
            return
        u.heard = now
        if m["kind"] == "welcome":
            u.sent = -1e9                                    # it has forgotten any command: send it again
        elif m["kind"] == "status":
            u.state, u.reported = m["state"], (m["id"], m["done"])
            if u.state != "estop":
                self._resetting.discard(robot)
            elif not self.stopped and robot not in self._resetting:
                self.estop(f"{robot} reports an emergency stop")

    def see(self, snap: Snapshot, now: float) -> None:
        """A new picture from perception."""
        self.snapshot = snap
        if not snap.healthy:
            return
        self._healthy = snap.t
        for u in self.units.values():
            r = snap.robots.get(u.marker)
            if r is not None:
                u.xy, u.seen = r.xy_mm, snap.t

    # --- every few milliseconds -------------------------------------------------------------------------

    def update(self, now: float) -> None:
        for r, u in self.units.items():
            self._watch(r, u)
        for r, u in self.units.items():
            if not u.channel.open:
                if now - u.hello >= HELLO_S:
                    u.hello = now
                    self._send(r, u.channel.hello())
                continue
            if now - max(u.heard, u.hello) > 4 * SILENT_S:    # it may have restarted
                u.hello = now
                self._send(r, u.channel.hello())
                continue
            if self.stopped:
                if now - u.beat >= BEAT_S:                   # keep saying it: a message can get lost
                    u.beat = now
                    self._send(r, u.channel.send("estop"))
                continue
            if now - u.beat >= BEAT_S:
                u.beat = now
                self._send(r, u.channel.send("reset" if r in self._resetting else "beat"))
            self._drive(r, u, now)

    def _centre(self, c: Cell) -> Tuple[float, float]:
        return (c[0] + 0.5) * self.cell_mm, (c[1] + 0.5) * self.cell_mm

    def _off_line(self, u: _Unit, a: Cell, b: Cell) -> float:
        """How far the robot is seen from the straight line between two cell centres."""
        (ax, ay), (bx, by), (x, y) = self._centre(a), self._centre(b), u.xy
        dx, dy = bx - ax, by - ay
        f = 0.0 if a == b else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        return math.hypot(x - ax - f * dx, y - ay - f * dy)

    def _watch(self, r: str, u: _Unit) -> None:
        if self.stopped or u.xy is None or u.seen < self._healthy:
            return
        a = self.engine.pos[r]
        b = self.engine.moving[r][2] if r in self.engine.moving else a
        off = self._off_line(u, a, b)
        if off > ASTRAY_MM:
            self.estop(f"{r} is {off:.0f} mm away from where it should be")

    def _why_hold(self, u: _Unit, to: Cell, now: float) -> str:
        if self.snapshot is None or now - self._healthy > STALE_S or not self.snapshot.healthy:
            return "no picture"
        if now - u.seen > UNSEEN_S:
            return "marker not seen"
        if self.snapshot.states[to[1], to[0]] != FREE:
            return "something is in the way"
        return ""

    def _drive(self, r: str, u: _Unit, now: float) -> None:
        eng = self.engine
        if r not in eng.moving:
            u.move, u.back, u.hold, u.blocked_since = None, False, "", None
            return
        a, b = eng.pos[r], eng.moving[r][2]
        if u.move is None or u.move[1:] != (a, b):
            self._next_id += 1
            u.move, u.back, u.sent, u.blocked_since = (self._next_id, a, b), False, -1e9, None
        to = a if u.back else b
        there = u.xy is not None and now - u.seen <= UNSEEN_S and math.dist(u.xy, self._centre(to)) <= AT_CELL_MM
        if there and u.reported == (u.move[0], True):
            if u.back:
                self.turned_back += 1
                self.say(f"{r} turned back: {b[0]},{b[1]} is blocked")
                eng.cancel_move(r)
            else:
                eng.finish_move(r)
            u.move = None
            return
        hold = self._why_hold(u, to, now)
        if hold != u.hold:
            u.hold, u.sent = hold, -1e9
        if hold == "something is in the way" and not u.back:
            if u.blocked_since is None:
                u.blocked_since = now
            elif now - u.blocked_since > TURN_BACK_S and self.snapshot.states[a[1], a[0]] == FREE:
                self._next_id += 1
                u.move, u.back, u.sent, u.hold = (self._next_id, a, b), True, -1e9, ""
        elif not hold:
            u.blocked_since = None
        if now - u.sent >= REPEAT_S:                         # repeated until carried out; the robot ignores repeats
            u.sent = now
            if u.hold:
                self._send(r, u.channel.send("hold"))
            else:
                x, y = self._centre(a if u.back else b)
                self._send(r, u.channel.send("move", id=u.move[0], x=x, y=y, speed=self.speed))

    # --- what the window shows ------------------------------------------------------------------------------

    def status(self, r: str, now: float) -> str:
        u = self.units[r]
        if self.stopped:
            return "stopped"
        if u.heard < 0 or u.state == "unknown":
            return "connecting"
        if not u.channel.open or now - u.heard > SILENT_S:
            return "no answer"
        return f"holding: {u.hold}" if u.hold else u.state
