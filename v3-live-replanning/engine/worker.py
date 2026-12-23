"""The planner in its own process (M2b).

Python runs one thread of Python code at a time (the GIL), so a planner running
in the same process would stall the robots' control loop for its whole budget.
`PlannerWorker` keeps one planner process alive and sends it one job at a time.

- The start method is set explicitly ("spawn" by default): it works the same on
  Linux, WSL2, macOS and Windows, and doesn't depend on Python 3.14 changing the
  Linux default from "fork" to "forkserver". Scripts that use the worker need an
  `if __name__ == "__main__":` guard.
- Jobs and results are plain tuples, lists and dicts. They travel through a local
  multiprocessing queue (pickled), never over the network.
- The deadline is cooperative: the planners check the clock themselves. If a job
  overruns twice its budget (counted from when the worker is ready), `overrun()`
  says so and `restart()` replaces the process; robots hold meanwhile.
- The worker keeps LaCAM's paused search between jobs for the same snapshot, so
  a search that runs out of time continues on the next job.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
from typing import Optional, Sequence, Tuple

from planner import Agent, Grid, PlanResult


def _worker_main(jobs, results, budget_s: float, max_nodes: Optional[int]) -> None:
    from planner import Agent as A, Grid as G, plan
    results.put(("ready",))
    kept = None                                                   # (snapshot key, paused LaCAM search)
    while True:
        job = jobs.get()
        if job is None:
            return
        job_id, rows, cols, blocked, agents = job
        key = (rows, cols, tuple(blocked), tuple(agents))
        grid = G(rows, cols, {tuple(c) for c in blocked})
        robots = [A(i, tuple(s), tuple(g), frozenset(avoid)) for i, s, g, avoid in agents]
        lacam = kept[1] if kept is not None and kept[0] == key else None
        r, search = plan(grid, robots, budget_s, lacam, max_nodes=max_nodes)
        kept = (key, search) if search is not None else None
        results.put(("result", job_id, {
            "status": r.status, "planner": r.planner, "message": r.message, "cost": r.cost,
            "elapsed_ms": r.elapsed_ms, "conflicts_resolved": r.conflicts_resolved,
            "paths": {k: [list(c) for c in v] for k, v in (r.paths or {}).items()}}))


class PlannerWorker:
    def __init__(self, budget_s: float = 0.1, start_method: str = "spawn", max_nodes: Optional[int] = None,
                 overrun_factor: float = 2.0):
        self.budget_s = budget_s
        self.max_nodes = max_nodes
        self.overrun_factor = overrun_factor
        self.ctx = mp.get_context(start_method)
        self.planning_ms = []                                     # measured times, for sizing the commit horizon
        self._start()

    def _start(self) -> None:
        self.jobs = self.ctx.Queue()
        self.results = self.ctx.Queue()
        self.proc = self.ctx.Process(target=_worker_main, args=(self.jobs, self.results, self.budget_s, self.max_nodes),
                                     daemon=True, name="v3-planner")
        self.proc.start()
        self.ready = False
        self._pending: Optional[Tuple[int, float]] = None         # (job id, time the budget started)

    def wait_ready(self, timeout_s: float = 30.0) -> bool:
        end = time.monotonic() + timeout_s
        while not self.ready and time.monotonic() < end and self.proc.is_alive():
            self._drain(block_s=0.05)
        return self.ready

    @property
    def busy(self) -> bool:
        return self._pending is not None

    def submit(self, job_id: int, grid: Grid, agents: Sequence[Agent]) -> None:
        """Send one job. Only one job is in flight; a new submit replaces the one awaited."""
        self.jobs.put((job_id, grid.rows, grid.cols, sorted(grid.blocked),
                       [(a.id, a.start, a.goal, tuple(sorted(a.avoid))) for a in agents]))
        self._pending = (job_id, time.monotonic())

    def poll(self, tick=None) -> Optional[Tuple[int, PlanResult]]:
        """The awaited job's result, if it has arrived. Never blocks."""
        return self._drain(block_s=0.0)

    def _drain(self, block_s: float):
        got = None
        while True:
            try:
                msg = self.results.get(timeout=block_s) if block_s else self.results.get_nowait()
            except queue.Empty:
                return got
            block_s = 0.0
            if msg[0] == "ready":
                self.ready = True
                if self._pending:
                    self._pending = (self._pending[0], time.monotonic())
            elif msg[0] == "result" and self._pending and msg[1] == self._pending[0]:
                d = msg[2]
                self.planning_ms.append(d["elapsed_ms"])
                paths = {k: [tuple(c) for c in v] for k, v in d["paths"].items()} or None
                got = (msg[1], PlanResult(status=d["status"], paths=paths, cost=d["cost"], planner=d["planner"],
                                          message=d["message"], elapsed_ms=d["elapsed_ms"],
                                          conflicts_resolved=d["conflicts_resolved"]))
                self._pending = None

    def overrun(self) -> bool:
        """True if the awaited job ran past twice its budget, or the process died."""
        if not self.proc.is_alive():
            return True
        if not self._pending or not self.ready:
            return False
        return time.monotonic() - self._pending[1] > self.overrun_factor * self.budget_s + 0.05

    def restart(self) -> None:
        self.close()
        self._start()

    def close(self) -> None:
        try:
            self.jobs.put(None)
        except (ValueError, OSError):
            pass
        self.proc.join(timeout=1.0)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=1.0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
