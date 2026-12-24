"""What runs on the robot: small, and safe whatever the controller does.

- Moves only while heartbeats arrive. `HEARTBEAT_S` without a genuine message and it
  stops where it is; it moves again only on a new command.
- One command moves it at most one cell, and never faster than its own speed limit.
- An emergency stop stays on until it is explicitly reset.
- A new session starts stopped.

This is the reference for real firmware. In the simulation it drives a point that
doesn't quite do what it is told: it is a little slow or fast, and drifts.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

from .protocol import Channel

HEARTBEAT_S = 0.3
MAX_SPEED = 150.0                          # mm/s
MAX_STEP_MM = 75.0                         # furthest a single command may send it: a cell, plus some correction
STATUS_EVERY_S = 0.1


class Robot:
    def __init__(self, name: str, key: bytes, xy: Tuple[float, float], pace: float = 1.0, seed: int = 0):
        self.name, self.channel = name, Channel(key, name, is_robot=True)
        self.x, self.y = xy                                  # where it really is
        self.pace = pace                                     # real speed as a share of the commanded speed
        self.rng = random.Random(seed)
        self.state = "stopped"                               # "stopped" | "ready" | "moving" | "held" | "estop"
        self.target: Optional[Tuple[float, float]] = None
        self.speed = 0.0
        self.move_id, self.done = -1, True
        self._heard = -1e9
        self._status_due = 0.0
        self.refused = 0
        # faults for tests
        self.jammed = False                                  # wheels turn, robot doesn't
        self.astray: Optional[Tuple[float, float]] = None    # drives off in this direction, mm/s

    # --- messages --------------------------------------------------------------------------------

    def receive(self, data: bytes, now: float) -> List[bytes]:
        m, reply = self.channel.receive(data)
        out = [reply] if reply else []
        if m is None:
            return out
        self._heard = now
        kind = m["kind"]
        if m.get("new"):                                     # a new controller knows nothing: stand still first
            self.target = None
            self.move_id, self.done = -1, True
            if self.state != "estop":
                self.state = "ready"
        if kind == "estop":
            self.state, self.target = "estop", None
        elif kind == "reset":
            if self.state == "estop":
                self.state = "ready"
        elif self.state == "estop":
            pass
        elif kind == "hold":
            if self.target is not None:
                self.state = "held"
        elif kind == "move":
            self._move(m)
        return out

    def _move(self, m) -> None:
        if m["id"] == self.move_id and self.done:            # a repeat of a command already carried out
            return
        if math.hypot(m["x"] - self.x, m["y"] - self.y) > MAX_STEP_MM or m["speed"] <= 0:
            self.refused += 1
            return
        self.move_id, self.done = m["id"], False
        self.target = (m["x"], m["y"])
        self.speed = min(m["speed"], MAX_SPEED)
        self.state = "moving"

    # --- driving ------------------------------------------------------------------------------------

    def tick(self, dt: float, now: float) -> List[bytes]:
        """Advance `dt` seconds. Returns datagrams to send."""
        if self.state == "moving" and now - self._heard > HEARTBEAT_S:
            self.state = "stopped"                           # the controller, or the link, is gone
        if self.astray is not None and self.state == "moving":
            self.x += self.astray[0] * dt
            self.y += self.astray[1] * dt
        elif self.state == "moving" and not self.jammed:
            dx, dy = self.target[0] - self.x, self.target[1] - self.y
            left, step = math.hypot(dx, dy), self.speed * self.pace * dt
            if left <= max(step, 1.0):
                self.x, self.y = self.target
                self.x += self.rng.gauss(0, 0.8)             # it never lands exactly
                self.y += self.rng.gauss(0, 0.8)
                self.target, self.done, self.state = None, True, "ready"
            else:
                side = self.rng.gauss(0, 0.02) * step        # wheels slip a little
                self.x += dx / left * step - dy / left * side
                self.y += dy / left * step + dx / left * side
        out = []
        if self.channel.open and now >= self._status_due:
            self._status_due = now + STATUS_EVERY_S
            out.append(self.channel.send("status", state=self.state, id=self.move_id, done=self.done))
        return out
