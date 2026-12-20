"""Independent plan checks for tests. They share no code with the planner."""
from collections import defaultdict, deque


def at(path, t):
    return path[min(t, len(path) - 1)]


def collisions(paths):
    """Every vertex collision and swap, as (kind, a, b, t)."""
    found = []
    ids = list(paths)
    horizon = max(len(p) for p in paths.values())
    for t in range(horizon):
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                pa, pb = paths[a], paths[b]
                if at(pa, t) == at(pb, t):
                    found.append(("vertex", a, b, t))
                if at(pa, t) != at(pa, t + 1) and at(pa, t) == at(pb, t + 1) and at(pb, t) == at(pa, t + 1):
                    found.append(("swap", a, b, t))
    return found


def illegal_moves(paths, grid):
    """Moves longer than one cell, or onto a blocked cell."""
    bad = []
    for a, p in paths.items():
        for t, c in enumerate(p):
            if not grid.is_free(c):
                bad.append((a, t, c))
            if t and abs(c[0] - p[t - 1][0]) + abs(c[1] - p[t - 1][1]) > 1:
                bad.append((a, t, c))
    return bad


def action_dependency_graph_has_cycle(paths):
    """Build the Action Dependency Graph of Hönig et al. (2019) and look for a cycle.

    Nodes are the move actions (waits dropped). Edges: each robot's moves in order;
    and robot i's move at time k out of cell s must happen before robot j's move
    at any time k' >= k into s.
    """
    actions = []  # (robot, time, from, to)
    for a, p in paths.items():
        for t in range(len(p) - 1):
            if p[t] != p[t + 1]:
                actions.append((a, t, p[t], p[t + 1]))
    succ = defaultdict(list)
    indeg = [0] * len(actions)
    last_of = {}
    for idx, (a, _t, _s, _g) in enumerate(actions):
        if a in last_of:
            succ[last_of[a]].append(idx)
            indeg[idx] += 1
        last_of[a] = idx
    for i, (a, k, s, _g) in enumerate(actions):
        for j, (b, k2, _s2, g2) in enumerate(actions):
            if a != b and k2 >= k and g2 == s:
                succ[i].append(j)
                indeg[j] += 1
    queue = deque(i for i in range(len(actions)) if indeg[i] == 0)
    seen = 0
    while queue:
        i = queue.popleft()
        seen += 1
        for j in succ[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                queue.append(j)
    return seen != len(actions)
