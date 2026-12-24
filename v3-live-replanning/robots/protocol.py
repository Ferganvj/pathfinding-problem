"""Messages between the controller and a robot.

Every datagram is a short JSON object followed by an HMAC-SHA256 tag. JSON is parsed
only after the tag has been checked, and every field is checked after that. Nothing
is ever unpickled.

- **Pre-shared key.** Both sides know a 32-byte key; it is never sent.
- **Session.** The controller says hello with a random number, the robot answers with
  one of its own, and both derive the session's key from the two. A recording of an
  earlier session is therefore useless, also after a restart. The robot changes over
  only when the first message signed with the new key arrives: a recorded hello gets
  an answer, but can't end the session that is running.
- **Sequence numbers** go up with every message in each direction. A repeated or late
  message is dropped.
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
    "hello": {"nonce": str}, "welcome": {"nonce": str, "yours": str},
    "beat": {}, "hold": {}, "estop": {}, "reset": {},
    "move": {"id": int, "x": float, "y": float, "speed": float},
    "status": {"state": str, "id": int, "done": bool},
}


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
        self._offer = ("", "")                                   # robot: the last hello's number, and its answer
        self._forget()

    def _forget(self) -> None:
        self._session: Optional[bytes] = None
        self._next: Optional[bytes] = None                   # robot: a session offered but not yet proven
        self._sent = 0
        self._seen = -1
        self._nonce = ""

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

    def _welcome(self, theirs: str) -> bytes:
        if self._offer[0] != theirs:                         # the same hello again gets the same answer, so a late
            self._offer = (theirs, secrets.token_hex(16))    # answer and a new one can't leave the two sides with
        nonce = self._offer[1]                               # different keys
        self._next = self._derive(theirs, nonce)
        return _seal(self._key, self._out, self.robot, {"kind": "welcome", "seq": 0, "nonce": nonce, "yours": theirs})

    # --- everything else, signed with the session's key ----------------------------------------------

    def send(self, kind: str, **fields) -> bytes:
        if self._session is None:
            raise RuntimeError("no session yet")
        self._sent += 1
        return _seal(self._session, self._out, self.robot, {"kind": kind, "seq": self._sent, **fields})

    def receive(self, data: bytes):
        """Returns (message or None, reply to send or None).

        On the robot's side, the first message of a new session has `"new": True`."""
        if self._next is not None:
            m = _open(self._next, self._in, self.robot, data)
            if m is not None and m["kind"] not in ("hello", "welcome"):
                self._session, self._next = self._next, None
                self._sent, self._seen = 0, m["seq"]
                return {**m, "new": True}, None
        if self._session is not None:
            m = _open(self._session, self._in, self.robot, data)
            if m is not None and m["kind"] not in ("hello", "welcome"):
                if m["seq"] <= self._seen:
                    self.dropped += 1
                    return None, None
                self._seen = m["seq"]
                return m, None
        m = _open(self._key, self._in, self.robot, data)
        if m is not None and self.is_robot and m["kind"] == "hello":
            return None, self._welcome(m["nonce"])
        if m is not None and not self.is_robot and m["kind"] == "welcome" and m["yours"] == self._nonce and not self.open:
            self._session = self._derive(self._nonce, m["nonce"])
            return m, None
        self.dropped += 1
        return None, None
