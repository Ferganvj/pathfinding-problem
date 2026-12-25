"""Messages between the controller and a robot.

Every datagram is a short JSON object followed by an HMAC-SHA256 tag. JSON is parsed
only after the tag has been checked, and every field is checked after that. Nothing
is ever unpickled.

- **Pre-shared key.** Both sides know a 32-byte key; it is never sent.
- **Session.** The controller says `hello` with a random number. The robot answers with
  one of its own, and the controller's `open` has to repeat that. Both derive the
  session's key from the two numbers. A greeting recorded earlier has the wrong number:
  it gets an answer, but changes nothing on the robot, so it can neither end a session
  nor get in the way of a new one.
- **Sequence numbers** go up with every message in each direction. A repeated message,
  or one overtaken by a later one, is dropped.
- **Freshness.** Every message to a robot names the last status received from it (`ack`).
  The robot knows when it sent that, so it can tell by its own clock how old the
  controller's picture of it is, however long messages were on their way.
- **Direction** is part of what is signed, so a message can't be bounced back.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import Dict, Optional

TAG = 32
MAX_BYTES = 400
TO_ROBOT, TO_CONTROLLER = "r", "c"
FIELDS = {                                                      # kind → the fields it must have, and their types
    "hello": {"nonce": str}, "welcome": {"nonce": str, "yours": str}, "open": {"nonce": str, "yours": str},
    "beat": {"ack": int}, "hold": {"ack": int}, "estop": {"ack": int, "by": str}, "reset": {"ack": int, "stop": int},
    "move": {"ack": int, "id": int, "x": float, "y": float, "speed": float},
    # stop: which emergency stop it is in (they are numbered), by: who ordered it ("" for its own button)
    "status": {"state": str, "id": int, "done": bool, "stop": int, "by": str},
}
GREETING = ("hello", "welcome", "open")


def new_key() -> bytes:
    return secrets.token_bytes(32)


def _seal(key: bytes, direction: str, robot: str, body: Dict) -> bytes:
    data = json.dumps(body, separators=(",", ":")).encode()
    return data + hmac.new(key, f"{direction}|{robot}|".encode() + data, hashlib.sha256).digest()


def _open(key: bytes, direction: str, robot: str, data: bytes) -> Optional[Dict]:
    """The message, or None if it isn't genuine or isn't well formed."""
    if not TAG < len(data) <= MAX_BYTES:
        return None
    body, tag = data[:-TAG], data[-TAG:]
    want = hmac.new(key, f"{direction}|{robot}|".encode() + body, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, want):
        return None
    try:
        m = json.loads(body)
    except ValueError:
        return None
    fields = FIELDS.get(m.get("kind")) if isinstance(m, dict) else None
    if fields is None or not isinstance(m.get("seq"), int):
        return None
    for name, kind in fields.items():
        v = m.get(name)
        if kind is float and isinstance(v, int) and not isinstance(v, bool):
            v = m[name] = float(v)
        if not isinstance(v, kind) or (kind is int and isinstance(v, bool)) or (kind is float and not abs(v) < 1e6):
            return None
    return m


class Channel:
    """One side of the conversation with one robot."""

    def __init__(self, key: bytes, robot: str, is_robot: bool):
        if len(key) != 32:
            raise ValueError("the pre-shared key must be 32 bytes")
        self._key, self.robot = key, robot
        self._out, self._in = (TO_CONTROLLER, TO_ROBOT) if is_robot else (TO_ROBOT, TO_CONTROLLER)
        self.is_robot = is_robot
        self.dropped = 0                                         # messages refused
        self._forget()
        if is_robot:
            self._nonce = secrets.token_hex(16)

    def _forget(self) -> None:
        self._session: Optional[bytes] = None
        self._sent = 0                                           # number of the last message sent
        self.seen = -1                                           # and of the last one received
        self._nonce = self._theirs = ""
        self.confirmed = False                                   # controller: the robot has answered in this session

    @property
    def open(self) -> bool:
        return self._session is not None

    def _derive(self, controller: str, robot: str) -> bytes:
        return hmac.new(self._key, f"session|{self.robot}|{controller}|{robot}".encode(), hashlib.sha256).digest()

    # --- the greeting, signed with the pre-shared key ---------------------------------------------

    def hello(self) -> bytes:
        """Controller: start (or restart) a session. Repeat until the robot answers."""
        if not self._nonce or self.open:
            self._forget()
            self._nonce = secrets.token_hex(16)
        return _seal(self._key, self._out, self.robot, {"kind": "hello", "seq": 0, "nonce": self._nonce})

    def open_up(self) -> bytes:
        """Controller, after the robot's welcome: repeat until `confirmed`."""
        return _seal(self._key, self._out, self.robot,
                     {"kind": "open", "seq": 0, "nonce": self._nonce, "yours": self._theirs})

    # --- everything else, signed with the session's key ----------------------------------------------

    def send(self, kind: str, **fields) -> bytes:
        if self._session is None:
            raise RuntimeError("no session yet")
        self._sent += 1
        if not self.is_robot:
            fields["ack"] = self.seen
        return _seal(self._session, self._out, self.robot, {"kind": kind, "seq": self._sent, **fields})

    def receive(self, data: bytes):
        """Returns (message or None, reply to send or None). On the robot's side, a message of
        kind "open" means: a new session has just begun."""
        if self._session is not None:
            m = _open(self._session, self._in, self.robot, data)
            if m is not None and m["kind"] not in GREETING:
                if m["seq"] <= self.seen:
                    self.dropped += 1
                    return None, None
                self.seen = m["seq"]
                self.confirmed = True
                return m, None
        m = _open(self._key, self._in, self.robot, data)
        if m is not None and self.is_robot:
            if m["kind"] == "hello":                             # answering changes nothing here
                return None, _seal(self._key, self._out, self.robot,
                                   {"kind": "welcome", "seq": 0, "nonce": self._nonce, "yours": m["nonce"]})
            if m["kind"] == "open" and hmac.compare_digest(m["yours"].encode(), self._nonce.encode()):
                session = self._derive(m["nonce"], self._nonce)
                self._forget()
                self._session, self._nonce = session, secrets.token_hex(16)     # each number opens one session
                return m, None
        elif m is not None and m["kind"] == "welcome" and m["yours"] == self._nonce and not self.open:
            self._theirs = m["nonce"]
            self._session = self._derive(self._nonce, self._theirs)
            return m, None
        self.dropped += 1
        return None, None
