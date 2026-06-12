"""High-level Conflict-Based Search planner."""
from __future__ import annotations
import math
import time
from typing import List, Optional
from .types import (
    Agent, CBSNode, Conflict, Constraint, Path, Solution,
    VertexConstraint, EdgeConstraint, VertexConflict, EdgeConflict,
)
from .grid import Grid, eq_cell
from .congestion import CongestionField
from .astar import a_star_low_level


class CBSResult:
    def __init__(self) -> None:
        self.solution: Optional[Solution] = None
        self.root_node: Optional[CBSNode] = None
        self.goal_node: Optional[CBSNode] = None
        self.tree: List[CBSNode] = []
        self.total_cost: float = 0.0
        self.ct_nodes_expanded: int = 0
        self.low_level_expansions: int = 0
        self.conflicts_detected: int = 0
        self.conflicts_resolved: int = 0
        self.computation_ms: float = 0.0


def path_cost(p: Optional[Path]) -> float:
    if p is None:
        return float("inf")
    if len(p) == 0:
        return 0.0
    last = len(p) - 1
    while last > 0 and eq_cell(p[last], p[last - 1]):
        last -= 1
    return float(last)


def sum_cost(sol: Solution) -> float:
    return sum(path_cost(sol[k]) for k in sol)


def _cell_at(p: Path, t: int):
    if not p:
        return None
    if t < 0:
        return p[0]
    if t >= len(p):
        return p[-1]
    return p[t]


def find_first_conflict(sol: Solution, agents: List[Agent]) -> Optional[Conflict]:
    ids = [a.id for a in agents]
    max_len = max((len(sol.get(i, [])) for i in ids), default=0)
    for t in range(max_len + 1):
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pi = sol.get(ids[i])
                pj = sol.get(ids[j])
                if not pi or not pj:
                    continue
                ai = _cell_at(pi, t)
                aj = _cell_at(pj, t)
                if ai is None or aj is None:
                    continue
                if eq_cell(ai, aj):
                    return VertexConflict(a=ids[i], b=ids[j], cell=ai, time=t)
                ai2 = _cell_at(pi, t + 1)
                aj2 = _cell_at(pj, t + 1)
                if ai2 and aj2 and eq_cell(ai, aj2) and eq_cell(aj, ai2) and not eq_cell(ai, aj2):
                    return EdgeConflict(a=ids[i], b=ids[j], from_cell=ai, to_cell=ai2, time=t)
    return None


def constraints_from_conflict(c: Conflict) -> List[Constraint]:
    if c.kind == "vertex":
        return [
            VertexConstraint(agent_id=c.a, cell=c.cell, time=c.time),
            VertexConstraint(agent_id=c.b, cell=c.cell, time=c.time),
        ]
    return [
        EdgeConstraint(agent_id=c.a, from_cell=c.from_cell, to_cell=c.to_cell, time=c.time),
        EdgeConstraint(agent_id=c.b, from_cell=c.to_cell, to_cell=c.from_cell, time=c.time),
    ]


def solve_cbs(
    grid: Grid,
    agents: List[Agent],
    congestion: Optional[CongestionField],
    congestion_weight: float,
    max_nodes: int = 200,
    max_time_ms: float = 4000,
    max_t: int = 200,
) -> CBSResult:
    start_t = time.perf_counter()
    result = CBSResult()

    counter = [0]

    def new_id() -> int:
        nid = counter[0]
        counter[0] += 1
        return nid

    # Build root solution by planning each agent in isolation, highest priority first.
    root_solution: Solution = {}
    root_ok = True
    for agent in sorted(agents, key=lambda a: -a.priority):
        r = a_star_low_level(
            grid, agent.start, agent.goal, [], agent.id,
            congestion, congestion_weight, max_t,
        )
        result.low_level_expansions += r.expansions
        if r.path is None:
            root_ok = False
        root_solution[agent.id] = r.path or [agent.start]

    root_cost = sum_cost(root_solution) if root_ok else float("inf")
    root_conflict = find_first_conflict(root_solution, agents)

    root = CBSNode(
        id=new_id(), parent_id=None, depth=0, constraints=[],
        solution=root_solution, cost=root_cost,
        conflict=root_conflict, added_constraint=None, status="open",
    )
    result.tree.append(root)
    result.root_node = root

    open_list: List[CBSNode] = [root]
    ct_expanded = 0

    while open_list and len(result.tree) < max_nodes:
        best = min(range(len(open_list)), key=lambda i: open_list[i].cost)
        node = open_list.pop(best)
        node.status = "expanded"
        ct_expanded += 1

        if math.isinf(node.cost):
            continue

        if node.conflict is None:
            node.status = "goal"
            result.goal_node = node
            break

        result.conflicts_detected += 1
        cs = constraints_from_conflict(node.conflict)
        resolved_any = False

        for new_constraint in cs:
            child_constraints = node.constraints + [new_constraint]
            child_solution: Solution = dict(node.solution)
            target = next(a for a in agents if a.id == new_constraint.agent_id)
            r = a_star_low_level(
                grid, target.start, target.goal, child_constraints,
                new_constraint.agent_id, congestion, congestion_weight, max_t,
            )
            result.low_level_expansions += r.expansions

            if r.path is None:
                child = CBSNode(
                    id=new_id(), parent_id=node.id, depth=node.depth + 1,
                    constraints=child_constraints, solution=child_solution,
                    cost=float("inf"), conflict=None,
                    added_constraint=new_constraint, status="pruned",
                )
                result.tree.append(child)
                continue

            child_solution[new_constraint.agent_id] = r.path
            child_cost = sum_cost(child_solution)
            child_conflict = find_first_conflict(child_solution, agents)
            child = CBSNode(
                id=new_id(), parent_id=node.id, depth=node.depth + 1,
                constraints=child_constraints, solution=child_solution,
                cost=child_cost, conflict=child_conflict,
                added_constraint=new_constraint, status="open",
            )
            result.tree.append(child)
            open_list.append(child)
            resolved_any = True

        if resolved_any:
            result.conflicts_resolved += 1

        if (time.perf_counter() - start_t) * 1000 > max_time_ms:
            break

    result.computation_ms = (time.perf_counter() - start_t) * 1000
    if result.goal_node:
        result.solution = result.goal_node.solution
        result.total_cost = result.goal_node.cost
    else:
        result.total_cost = root.cost
    result.ct_nodes_expanded = ct_expanded
    return result
