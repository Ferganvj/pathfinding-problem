"""The controller's side: the engine's moves become commands, and what the camera sees decides.

The engine works as before; its moves for these robots just don't end by the clock.
A move is finished only when the robot says so *and* the camera sees its marker in the
new cell. Until then the engine keeps both cells for it and nobody else enters them.

**In the plan or out of it.** The plan may only count on a robot that answers and is where
the plan has it. Any other robot is taken out: the cells it covers, or may still reach,
are blocked for the others, who plan around it. That happens when a robot
- hasn't been seen yet (every robot starts this way, so a restart needs no memory),
- doesn't answer for `SILENT_S`,
- doesn't get anywhere for `STUCK_S`,
- is seen `off_place_mm` or more from where it should be (the clearance two robots have
  between them, shared), or
- finds something in the cell it is entering that is still there after `TURN_BACK_S`.
While it is out, the controller drives it to the centre of a free cell it already covers.
Once the camera sees it there, it goes back into the plan.

**Holding.** A robot is told to hold, mid-move if need be, while the picture is stale or
the table isn't found, while its marker can't be seen, or while something is in the cell
it is heading for.

**Everything stops,** until someone resets it, when a robot is seen `ASTRAY_MM` off its
place, when a robot reports an emergency stop that wasn't ordered here (its own button,
say), or when `estop()` is called. A reset clears the stops people could know about when
they pressed it, and no others. Robots then carry on from where they are seen.
"""
from __future__ import annotations

import math
import secrets
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Iterable, Optional, Set, Tuple

from world import FREE, Snapshot

from .protocol import Channel

Cell = Tuple[int, int]
BEAT_S, HELLO_S, REPEAT_S = 0.1, 0.5, 0.25
STALE_S = 0.4                              # no healthy picture for this long: hold everyone
UNSEEN_S = 0.3                             # nor this robot's marker: hold it
SILENT_S = 1.0                             # nothing heard from a robot
STUCK_S = 5.0                              # told to move, free to move, and still not there
RETRY_S = 5.0                              # how long a stuck robot stays out at first; doubles each time
TURN_BACK_S = 1.5
AT_CELL_MM = 5.0                           # this close to the centre counts as there
ASTRAY_MM = 25.0                           # this far off its place: stop everything
LOOKS = 3                                  # a robot is off its place only if this many pictures in a row say so


@dataclass
class _Unit:
    channel: Channel
    marker: int
    heard: float = -1e9
    beat: float = -1e9
    sent: float = -1e9
    hello: float = -1e9
    seen: float = -1e9
    looks: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=LOOKS))
    move: Optional[Tuple[int, Cell]] = None                  # (id, cell it is being sent to)
    reported: Tuple[int, bool] = (-1, True)                  # (move id, done) as the robot says
    state: str = "unknown"
    stop: int = 0                                            # the emergency stop it reports, and who ordered it
    by: str = ""
    clear: Optional[int] = None                              # the stop a person has cleared
    hold: str = ""
    blocked_since: Optional[float] = None
    free_since: Optional[float] = None                       # since when nothing kept it from finishing its move
    out: str = "not seen yet"                                # why it isn't in the plan, or ""
    keep: Set[Cell] = field(default_factory=set)             # cells it may still reach by an earlier command
    far: Optional[float] = None                              # while out: how far off its cell was when it set out
    retry: float = -1e9
    stuck: int = 0

    @property
    def xy(self) -> Optional[Tuple[float, float]]:
        """Where it is: the middle of the last looks, so one bad picture doesn't count."""
        if not self.looks:
            return None
        xs, ys = sorted(p[0] for p in self.looks), sorted(p[1] for p in self.looks)
        return xs[len(xs) // 2], ys[len(ys) // 2]


class Fleet:
    def __init__(self, engine, keys: Dict[str, bytes], markers: Dict[str, int], send: Callable[[str, bytes], None],
                 cell_mm: float = 50.0, radius_mm: float = 20.0, speed: float = 100.0,
                 say: Callable[[str], None] = lambda text: None):
        self.engine, self.cell_mm, self.radius_mm, self.speed = engine, cell_mm, radius_mm, speed
        self._send, self.say = send, say
        self.off_place_mm = max(3.0, cell_mm / 2 - radius_mm)
        self.units = {r: _Unit(Channel(keys[r], r, is_robot=False), markers[r]) for r in keys}
        engine.external = set(keys)
        self.snapshot: Optional[Snapshot] = None
        self._healthy = -1e9
        self._next_id = 0
        self._me = secrets.token_hex(4)                      # tells this controller's stops from an earlier one's
        self._stops = 0
        self._cleared: Set[str] = set()                      # stops ordered here that a person has reset
        self.stopped = ""                                    # why everything is stopped, or ""
        for r in self.units:                                 # wherever the engine thinks they are: look first
            engine.leave(r, engine.occupied().get(r, ()))
        self.taken_out = 0

    # --- outside -------------------------------------------------------------------------------------

    @property
    def _by(self) -> str:
        return f"{self._me}:{self._stops}"

    def estop(self, why: str = "emergency stop") -> None:
        if not self.stopped:
            self.stopped = why
            self._stops += 1
            self.say(f"ALL STOPPED: {why}")
        for u in self.units.values():
            u.beat = -1e9                                    # tell them at the next opportunity, and go on telling them

    def reset(self) -> None:
        """After someone has looked. Clears what was reported up to now, nothing that comes later."""
        self._cleared.add(self._by)
        for r, u in self.units.items():
            u.clear = u.stop if u.state == "estop" else None
            self._take_out(r, u, "after a stop")
        self.stopped = ""
        self.say("Reset: robots carry on from where they are")

    def receive(self, robot: str, data: bytes, now: float) -> None:
        u = self.units.get(robot)
        if u is None:
            return
        m, _ = u.channel.receive(data)
        if m is None:
            return
        if m["kind"] == "welcome":
            u.sent = u.beat = -1e9
        elif m["kind"] == "status":
            u.heard = now
            u.state, u.reported, u.stop, u.by = m["state"], (m["id"], m["done"]), m["stop"], m["by"]
            if u.state == "estop" and not self.stopped and u.stop != u.clear:
                if u.by in self._cleared:                    # our own stop, already reset: it arrived late
                    u.clear = u.stop
                else:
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
                if snap.t - u.seen > UNSEEN_S:
                    u.looks.clear()                          # it may have been carried off meanwhile
                u.looks.append(r.xy_mm)
                u.seen = snap.t
        for r, u in self.units.items():                      # before anyone may move on this picture
            if u.out and u.xy is not None:
                self._reserve(r, u)

    def _reserve(self, r: str, u: _Unit) -> None:
        """Block the cells a robot that is out is in, connected or not, and those it may still get to."""
        self.engine.leave(r, self._covers(u.xy) | u.keep | ({u.move[1]} if u.move else set()))

    # --- geometry --------------------------------------------------------------------------------------

    def _centre(self, c: Cell) -> Tuple[float, float]:
        return (c[0] + 0.5) * self.cell_mm, (c[1] + 0.5) * self.cell_mm

    def _off_line(self, xy, a: Cell, b: Cell) -> float:
        """How far a place is from the straight line between two cell centres."""
        (ax, ay), (bx, by), (x, y) = self._centre(a), self._centre(b), xy
        dx, dy = bx - ax, by - ay
        f = 0.0 if a == b else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        return math.hypot(x - ax - f * dx, y - ay - f * dy)

    def _covers(self, xy, spare: float = 2.0) -> Set[Cell]:
        """The cells a robot's body is in, with a little to spare."""
        r, out = self.radius_mm + spare, set()
        for cx in range(int((xy[0] - r) // self.cell_mm), int((xy[0] + r) // self.cell_mm) + 1):
            for cy in range(int((xy[1] - r) // self.cell_mm), int((xy[1] + r) // self.cell_mm) + 1):
                dx = max(cx * self.cell_mm - xy[0], 0, xy[0] - (cx + 1) * self.cell_mm)
                dy = max(cy * self.cell_mm - xy[1], 0, xy[1] - (cy + 1) * self.cell_mm)
                if dx * dx + dy * dy < r * r:
                    out.add((cx, cy))
        return out

    # --- every few milliseconds -------------------------------------------------------------------------

    def update(self, now: float) -> None:
        for r, u in self.units.items():
            self._judge(r, u, now)
        for r, u in self.units.items():
            if not self._connected(r, u, now):
                continue
            if self.stopped:
                if now - u.beat >= BEAT_S:                   # keep saying it: a message can get lost
                    u.beat = now
                    self._send(r, u.channel.send("estop", by=self._by))
                continue
            if now - u.beat >= BEAT_S:
                u.beat = now
                if u.state == "estop" and u.clear == u.stop:
                    self._send(r, u.channel.send("reset", stop=u.stop))
                else:
                    self._send(r, u.channel.send("beat"))
            if u.state != "estop":
                self._bring_back(r, u, now) if u.out else self._drive(r, u, now)

    def _connected(self, r: str, u: _Unit, now: float) -> bool:
        ch = u.channel
        if ch.open and not ch.confirmed and now - u.hello < 2 * HELLO_S:
            if now - u.beat >= BEAT_S:
                u.beat = now
                self._send(r, ch.open_up())
            return False
        if not ch.confirmed or now - max(u.heard, u.hello) > 2 * SILENT_S:      # new, or it may have restarted
            if now - u.hello >= HELLO_S:
                u.hello = now
                self._send(r, ch.hello())
            return False
        return True

    def _take_out(self, r: str, u: _Unit, why: str) -> None:
        """Out of the plan. Blocked for the others: where it is, and where it may still go."""
        cells = self.engine.occupied().get(r, set()) | u.keep
        if u.move is not None:
            cells = cells | {u.move[1]}
        if u.xy is not None:
            cells = cells | self._covers(u.xy)
        u.keep = set(cells)
        self.engine.leave(r, cells)
        if not u.out:
            self.taken_out += 1
            self.say(f"{r} is out of the plan: {why}")
        u.out, u.move, u.hold, u.blocked_since, u.free_since = why, None, "", None, None

    def _judge(self, r: str, u: _Unit, now: float) -> None:
        """Can the plan still count on this robot? And is anything badly wrong?"""
        if not u.out and now - u.heard > SILENT_S:
            self._take_out(r, u, "no answer")
        if self.stopped or u.xy is None or u.seen < self._healthy:
            return
        if u.out:                                            # being sent to a cell: it must not get further from it
            if u.move is None or u.reported[0] != u.move[0]:
                return                                       # it may still be carrying out an earlier command
            gap = min(math.dist(p, self._centre(u.move[1])) for p in u.looks)
            u.far = gap if u.far is None else u.far
            off = gap - u.far
        else:
            a = self.engine.pos[r]
            b = self.engine.moving[r][2] if r in self.engine.moving else a
            off = min(self._off_line(p, a, b) for p in u.looks)
        if len(u.looks) < LOOKS:
            return
        if off >= (ASTRAY_MM / 2 if u.out else ASTRAY_MM):
            self._take_out(r, u, "off its place")
            self.estop(f"{r} is {off:.0f} mm away from where it should be")
        elif not u.out and off >= self.off_place_mm:
            self._take_out(r, u, "off its place")

    def _why_hold(self, u: _Unit, to: Cell, now: float) -> str:
        if self.snapshot is None or now - self._healthy > STALE_S or not self.snapshot.healthy:
            return "no picture"
        if now - u.seen > UNSEEN_S:
            return "marker not seen"
        if self.snapshot.states[to[1], to[0]] != FREE:
            return "something is in the way"
        # Whatever the engine believes: not into a cell where another robot is seen.
        if any(q is not u and q.looks and to in self._covers(q.looks[-1], 0.0) for q in self.units.values()):
            return "a robot is in the way"
        return ""

    def _there(self, u: _Unit, cell: Cell, now: float) -> bool:
        return (u.xy is not None and now - u.seen <= UNSEEN_S
                and math.dist(u.looks[-1], self._centre(cell)) <= AT_CELL_MM)

    def _drive(self, r: str, u: _Unit, now: float) -> None:
        """A robot in the plan: carry out the move the engine has started for it."""
        eng = self.engine
        if r not in eng.moving:
            u.move, u.hold, u.blocked_since, u.free_since = None, "", None, None
            return
        to = eng.moving[r][2]
        if u.move is None or u.move[1] != to:
            self._new_move(u, to)
        if u.reported == (u.move[0], True) and self._there(u, to, now):
            eng.finish_move(r)
            u.move, u.stuck = None, 0
            return
        self._command(r, u, to, now)
        if u.hold.endswith("in the way"):
            u.blocked_since = u.blocked_since or now
            if now - u.blocked_since > TURN_BACK_S:
                self._take_out(r, u, f"{to[0]},{to[1]} is blocked")
                return
        elif not u.hold:
            u.blocked_since = None
        u.free_since = None if u.hold else (u.free_since or now)
        if u.free_since is not None and now - u.free_since > STUCK_S:
            self._take_out(r, u, "it isn't getting anywhere")
            u.retry = now + RETRY_S * 2 ** min(u.stuck, 4)
            u.stuck += 1

    def _bring_back(self, r: str, u: _Unit, now: float) -> None:
        """A robot out of the plan: get it to the centre of a cell, then put it back in."""
        if u.xy is None or now - u.seen > UNSEEN_S or not self.snapshot.healthy or now - self._healthy > STALE_S:
            if u.move is not None:
                self._command(r, u, u.move[1], now)          # it can't be seen: this tells it to hold
            return
        covers = self._covers(u.xy)
        if u.move is not None and u.reported[0] == u.move[0]:
            u.keep = {u.move[1]}                             # it has taken the new command: nowhere else to go
        others: Iterable[Set[Cell]] = (c for q, c in self.engine.occupied().items() if q != r)
        taken = set().union(*others) if len(self.units) > 1 else set()
        free = [c for c in covers if 0 <= c[0] < self.engine.cols and 0 <= c[1] < self.engine.rows
                and self.snapshot.states[c[1], c[0]] == FREE and c not in taken]
        home = min(free, key=lambda c: math.dist(u.xy, self._centre(c)), default=None)
        if home is None:
            if u.move is not None:
                self._command(r, u, u.move[1], now)
            self._reserve(r, u)
            return
        if self._there(u, home, now) and u.state in ("ready", "stopped", "held") and now >= u.retry \
                and (u.move is None or u.reported[1]):
            u.keep = set()
            if self.engine.join(r, home):
                u.out, u.move, u.hold = "", None, ""
                self.say(f"{r} is in the plan, at {home[0]},{home[1]}")
                return
        elif u.move is None or (u.move[1] != home and (u.hold.endswith("in the way") or u.reported[1])):
            if u.move is not None:
                u.keep = u.keep | {u.move[1]}
            self._new_move(u, home)
            u.far = None
        self._reserve(r, u)
        if u.move is not None:
            self._command(r, u, u.move[1], now)

    def _new_move(self, u: _Unit, to: Cell) -> None:
        self._next_id += 1
        u.move, u.sent, u.blocked_since, u.free_since = (self._next_id, to), -1e9, None, None

    def _command(self, r: str, u: _Unit, to: Cell, now: float) -> None:
        """Send a robot to a cell, or tell it to hold. Repeated until carried out; repeats do no harm."""
        hold = self._why_hold(u, to, now)
        if hold != u.hold:
            u.hold, u.sent = hold, -1e9
        if now - u.sent >= REPEAT_S:
            u.sent = now
            if hold:
                self._send(r, u.channel.send("hold"))
            else:
                x, y = self._centre(to)
                self._send(r, u.channel.send("move", id=u.move[0], x=x, y=y, speed=self.speed))

    # --- what the window shows ------------------------------------------------------------------------------

    def status(self, r: str, now: float) -> str:
        u = self.units[r]
        if self.stopped:
            return "stopped"
        if u.heard < 0:
            return "connecting"
        if now - u.heard > SILENT_S:
            return "no answer"
        if u.hold:
            return f"holding: {u.hold}"
        return f"out of the plan: {u.out}" if u.out else u.state
