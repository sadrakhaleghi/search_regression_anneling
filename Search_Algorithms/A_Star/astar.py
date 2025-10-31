import heapq
from typing import Any, Dict, List, Optional, Tuple, Set

# ------------------Types & Config------------------
Action = str
Pos    = Tuple[int, int]
Key3   = Tuple[Pos, frozenset, int]   # (agent_pos, remaining_targets, enemy_cycle_mod)
Key2   = Tuple[Pos, int]              # (agent_pos, enemy_cycle_mod)

WEIGHT_H: float = 50
#------------------------------------------------------------


#------------------ Utilities ------------------
def manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def enemy_cycle_len(state: Any) -> int:
    path = state.get_enemy_path()
    return max(1, len(path) if path is not None else 0)


def can_wait_next_step(state: Any) -> bool:

    enemy_next = state.get_enemy_next_position()
    return (enemy_next is not None) and (manhattan(state.get_agent_position(), enemy_next) <= 1)


def is_enemy_next_cell(state: Any) -> bool:
    """Prune: skip states where agent stands exactly where the enemy will be next step."""
    enemy_next = state.get_enemy_next_position()
    return (enemy_next is not None) and (state.get_agent_position() == enemy_next)


def f_score(g_cost: float, h_cost: float, w: float = WEIGHT_H) -> float:

    return g_cost + w * h_cost
#------------------------------------------------------------


# ------------------ MST (Minimum Spanning Tree)------------------
def mst_cost(points: List[Pos], dist) -> float:
    """
    Prim's algorithm: MST cost over 'points' with distance metric dist(a,b).
    Returns 0 for |points| <= 1.
    """
    if len(points) <= 1:
        return 0.0

    used: Set[Pos] = set()
    total = 0.0

    # Start from points[0]
    start = points[0]
    used.add(start)

    pq: List[Tuple[float, Pos]] = []
    for q in points[1:]:
        heapq.heappush(pq, (dist(start, q), q))

    while pq and len(used) < len(points):
        w, v = heapq.heappop(pq)
        if v in used:
            continue
        used.add(v)
        total += w
        for u in points:
            if u not in used:
                heapq.heappush(pq, (dist(v, u), u))

    return total
#------------------------------------------------------------


# ------------------ Heuristics ------------------
def h_multi_mst_manhattan(state: Any) -> float:
    """
    Multi-target heuristic (admissible):
      h(s) = min_dist(agent → any target, Manhattan) + MST_cost(targets, Manhattan)
    """
    targets = list(state.get_targets_positions())
    if not targets:
        return 0.0

    agent = state.get_agent_position()
    d_to_nearest = min(manhattan(agent, t) for t in targets)
    mst = mst_cost(targets, manhattan)
    return d_to_nearest + mst


def h_multi_mst_terrain(state: Any, terrain_dists: Dict[Pos, Dict[Pos, int]]) -> float:

    targets = list(state.get_targets_positions())
    if not targets:
        return 0.0

    agent = state.get_agent_position()

    # agent → target
    def d_agent_to_target(t: Pos) -> float:
        return terrain_dists.get(t, {}).get(agent, manhattan(agent, t))

    d_to_nearest = min(d_agent_to_target(t) for t in targets)

    # target ↔ target
    def d_target_to_target(a: Pos, b: Pos) -> float:
        dab = terrain_dists.get(a, {}).get(b)
        if dab is not None:
            return dab
        # fall back safely
        return manhattan(a, b)

    mst = mst_cost(targets, d_target_to_target)
    return d_to_nearest + mst
#------------------------------------------------------------


# ╔════════════════════ A* (simple, tmod-aware) ═══════════╗
def astar_simple(initial_state: Any, w: float = WEIGHT_H) -> List[Action]:

    if initial_state.is_goal_state():
        return []

    period = enemy_cycle_len(initial_state)

    # Open-set items: (f_cost, g_cost, tie_breaker, state, actions_so_far, time_mod)
    h0 = h_multi_mst_manhattan(initial_state)
    open_set: List[Tuple[float, float, int, Any, List[Action], int]] = [(f_score(0.0, h0, w), 0.0, 0, initial_state, [], 0)]
    tie_breaker = 1

    best_cost: Dict[Key3, float] = {}

    def key3(state: Any, time_mod: int) -> Key3:
        pos: Pos = state.get_agent_position()
        remaining = state.get_targets_frozenset() if hasattr(state, "get_targets_frozenset") \
                    else frozenset(state.get_targets_positions())
        return (pos, remaining, time_mod)

    while open_set:
        f, g, _, state, actions_so_far, time_mod = heapq.heappop(open_set)

        k = key3(state, time_mod)
        if g >= best_cost.get(k, float("inf")):
            continue
        best_cost[k] = g

        if state.is_goal_state():
            return actions_so_far

        wait_flag = can_wait_next_step(state)

        for action, step_cost, next_state in state.get_successors(toward_walls=True):
            if next_state.is_collision_state() or is_enemy_next_cell(next_state):
                continue

            new_g = g + step_cost
            new_time_mod = (time_mod + 1) % period
            nk = key3(next_state, new_time_mod)
            if new_g < best_cost.get(nk, float("inf")):
                h = h_multi_mst_manhattan(next_state)
                heapq.heappush(
                    open_set,
                    (f_score(new_g, h, w), new_g, tie_breaker, next_state, actions_so_far + [action], new_time_mod)
                )
                tie_breaker += 1

    return []  # no plan found
#------------------------------------------------------------


# ---------- Terrain-aware distance precompute (for multi-target)-------------
def precompute_terrain_distances(initial_state: Any) -> Dict[Pos, Dict[Pos, int]]:

    rows, cols = initial_state.get_grid_size()
    distances: Dict[Pos, Dict[Pos, int]] = {}

    # All valid (non-rock) cells
    valid_cells: Set[Pos] = {
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if not initial_state.is_rock_position((r, c))
    }

    for target in initial_state.get_targets_positions():
        dist: Dict[Pos, int] = {target: 0}
        pq: List[Tuple[int, Pos]] = [(0, target)]
        while pq:
            d, pos = heapq.heappop(pq)
            if d > dist.get(pos, float("inf")):
                continue

            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                np = (pos[0] + dr, pos[1] + dc)
                if np not in valid_cells:
                    continue
                nd = d + initial_state.get_terrain_cost(np)
                if nd < dist.get(np, float("inf")):
                    dist[np] = nd
                    heapq.heappush(pq, (nd, np))

        distances[target] = dist

    return distances


def pick_nearest_target_by_terrain(state: Any, terrain_dists: Dict[Pos, Dict[Pos, int]]) -> Optional[Pos]:

    agent = state.get_agent_position()
    targets = state.get_targets_positions()
    if not targets:
        return None

    best_target: Optional[Pos] = None
    best_dist = float("inf")
    for t in targets:
        d = terrain_dists.get(t, {}).get(agent, manhattan(agent, t))
        if d < best_dist:
            best_dist, best_target = d, t
    return best_target
#------------------------------------------------------------


# ---------------- A* for a single target (a “leg”) ----------------
def astar_leg(initial_state: Any, target: Pos, terrain_dists: Dict[Pos, Dict[Pos, int]],
              w: float = WEIGHT_H) -> Tuple[List[Action], Any]:

    if target not in initial_state.get_targets_positions():
        return [], initial_state

    period = enemy_cycle_len(initial_state)

    def h_to_target(state: Any) -> float:
        pos = state.get_agent_position()
        return terrain_dists.get(target, {}).get(pos, manhattan(pos, target))

    # Open set: (f_cost, g_cost, tie_breaker, state, actions_so_far, time_mod)
    h0 = h_to_target(initial_state)
    open_set: List[Tuple[float, float, int, Any, List[Action], int]] = [(f_score(0.0, h0, w), 0.0, 0, initial_state, [], 0)]
    tie_breaker = 1

    best_cost: Dict[Key2, float] = {}

    def key2(state: Any, time_mod: int) -> Key2:
        return (state.get_agent_position(), time_mod)

    while open_set:
        f, g, _, state, actions_so_far, time_mod = heapq.heappop(open_set)

        k = key2(state, time_mod)
        if g >= best_cost.get(k, float("inf")):
            continue
        best_cost[k] = g

        # Target captured?
        if target not in state.get_targets_positions():
            return actions_so_far, state

        wait_flag = can_wait_next_step(state)

        for action, step_cost, next_state in state.get_successors(toward_walls=wait_flag):
            if next_state.is_collision_state() or is_enemy_next_cell(next_state):
                continue

            new_g = g + step_cost
            new_time_mod = (time_mod + 1) % period
            nk = key2(next_state, new_time_mod)
            if new_g < best_cost.get(nk, float("inf")):
                heapq.heappush(
                    open_set,
                    (f_score(new_g, h_to_target(next_state), w), new_g, tie_breaker, next_state, actions_so_far + [action], new_time_mod)
                )
                tie_breaker += 1

    # No progress → signal failure to caller
    return [], initial_state
#------------------------------------------------------------


# ----------------------- Main A* (sequential, multi-target) ------------------
def astar(initial_state: Any, w: float = WEIGHT_H) -> List[Action]:
    """
    Weighted A* with enemy-cycle awareness.
      • If ≤ 2 targets: run single-pass Weighted A* with MST+Manhattan heuristic
      • If > 2 targets: precompute terrain distances, then repeatedly:
           pick nearest target (terrain-aware) → run a leg A* to that target
      • All pushes to the open-set use f = g + w*h (Weighted A*)

    """
    num_targets = len(initial_state.get_targets_positions())
    if num_targets <= 2:
        return astar_simple(initial_state, w=w)

    terrain_dists = precompute_terrain_distances(initial_state)

    full_plan: List[Action] = []
    state = initial_state

    while not state.is_goal_state():
        target = pick_nearest_target_by_terrain(state, terrain_dists)
        if target is None:
            # Unreachable or no targets left
            break

        segment_actions, state_after = astar_leg(state, target, terrain_dists, w=w)
        if not segment_actions:
            # Leg failed → fallback to single-pass variant from current state
            return full_plan + astar_simple(state, w=w)

        full_plan.extend(segment_actions)
        state = state_after

    return full_plan
#------------------------------------------------------------
