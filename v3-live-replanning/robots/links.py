"""How datagrams travel: over UDP for real robots, or a made-up radio for tests."""
from __future__ import annotations

import heapq
import random
import socket
from typing import Dict, List, Tuple

from .protocol import MAX_BYTES


class UdpLink:
    """One UDP socket. The controller gives every robot's address; a robot answers whoever wrote last.

    UDP has no security of its own: that is the protocol's job (robots/protocol.py).
    """

    def __init__(self, bind: Tuple[str, int] = ("127.0.0.1", 0), peers: Dict[str, Tuple[str, int]] | None = None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(bind)
        self.sock.setblocking(False)
        self.peers = dict(peers or {})
        self.address = self.sock.getsockname()

    def send(self, name: str, data: bytes) -> None:
        if name in self.peers:
            try:
                self.sock.sendto(data, self.peers[name])
            except OSError:                                  # unreachable: the heartbeat deals with that
                pass

    def poll(self) -> List[Tuple[Tuple[str, int], bytes]]:
        out = []
        while len(out) < 200:
            try:
                data, who = self.sock.recvfrom(MAX_BYTES + 1)
            except (BlockingIOError, ConnectionResetError):
                break
            out.append((who, data))
        return out

    def name_of(self, address) -> str | None:
        return next((n for n, a in self.peers.items() if a == address), None)

    def close(self) -> None:
        self.sock.close()


class Radio:
    """Delays, loses, repeats and reorders datagrams, in simulated time."""

    def __init__(self, loss: float = 0.0, delay_s: Tuple[float, float] = (0.005, 0.03), repeat: float = 0.0, seed: int = 0):
        self.loss, self.delay_s, self.repeat = loss, delay_s, repeat
        self.rng = random.Random(seed)
        self.cut: set = set()                                # robots nobody can reach
        self._air: List = []
        self._n = 0
        self.heard: List[Tuple[str, str, bytes]] = []        # everything sent, as an eavesdropper hears it

    def send(self, to: str, robot: str, data: bytes, now: float) -> None:
        """`to`: "robot" or "controller"."""
        self.heard.append((to, robot, data))
        if robot in self.cut or self.rng.random() < self.loss:
            return
        for _ in range(2 if self.rng.random() < self.repeat else 1):
            self._n += 1
            heapq.heappush(self._air, (now + self.rng.uniform(*self.delay_s), self._n, to, robot, data))

    def arrive(self, now: float) -> List[Tuple[str, str, bytes]]:
        out = []
        while self._air and self._air[0][0] <= now:
            _, _, to, robot, data = heapq.heappop(self._air)
            if robot not in self.cut:
                out.append((to, robot, data))
        return out
