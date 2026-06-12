"""Domain types for the CBS simulator."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Union


@dataclass(frozen=True)
class Cell:
    x: int
    y: int


@dataclass
class Agent:
    id: str
    label: str
    color: str
    start: Cell
    goal: Cell
    priority: int = 1


@dataclass
class VertexConstraint:
    agent_id: str
    cell: Cell
    time: int
    kind: str = "vertex"


@dataclass
class EdgeConstraint:
    agent_id: str
    from_cell: Cell
    to_cell: Cell
    time: int
    kind: str = "edge"


Constraint = Union[VertexConstraint, EdgeConstraint]


@dataclass
class VertexConflict:
    a: str
    b: str
    cell: Cell
    time: int
    kind: str = "vertex"


@dataclass
class EdgeConflict:
    a: str
    b: str
    from_cell: Cell
    to_cell: Cell
    time: int
    kind: str = "edge"


Conflict = Union[VertexConflict, EdgeConflict]
Path = List[Cell]
Solution = Dict[str, Path]


@dataclass
class CBSNode:
    id: int
    parent_id: Optional[int]
    depth: int
    constraints: List[Constraint]
    solution: Solution
    cost: float
    conflict: Optional[Conflict]
    added_constraint: Optional[Constraint]
    status: str  # 'open' | 'expanded' | 'goal' | 'pruned'


@dataclass
class LogEntry:
    id: int
    time: float
    level: str
    message: str


@dataclass
class MetricsSnapshot:
    total_cost: float = 0.0
    conflicts_detected: int = 0
    conflicts_resolved: int = 0
    ct_nodes_expanded: int = 0
    low_level_expansions: int = 0
    computation_ms: float = 0.0
    makespan: int = 0
    flowtime: int = 0
    last_solve_at: float = 0.0


@dataclass
class SimConfig:
    rows: int = 16
    cols: int = 22
    obstacle_density: float = 0.16
    congestion_mode: str = "predictive"  # 'off' | 'static' | 'predictive'
    congestion_weight: float = 4.0
    prediction_horizon: int = 24
    speed_ms: int = 350
