import heapq
from typing import Any, Dict, List, Optional, Tuple

Action = str
Key = Tuple[Tuple[int, int], frozenset, int]  # (agent_pos, remaining_targets, enemy_cycle_mod)

def ucs(initial_state: Any) -> Optional[List[Action]]:

    if initial_state.is_goal_state():
        return []

    def enemy_period(s: Any) -> int:
        path = s.get_enemy_path()
        return max(1, len(path) if path is not None else 0)

    def make_key(s: Any, tmod: int) -> Key:
        return (s.get_agent_position(), s.get_targets_frozenset(), tmod)

    def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def allow_wait(s: Any) -> bool:
        """Allow 'wait' (toward_walls=True) only if enemy will be adjacent next step."""
        enext = s.get_enemy_next_position()
        if enext is None:
            return False
        return manhattan(s.get_agent_position(), enext) <= 1

    def avoid_enemy_next_position(s: Any) -> bool:
        enext = s.get_enemy_next_position()
        return enext is not None and s.get_agent_position() == enext

    period = enemy_period(initial_state)

    # PQ items: (g, tie, state, path, tmod)
    pq: List[Tuple[float, int, Any, List[Action], int]] = [(0.0, 0, initial_state, [], 0)]
    best_g: Dict[Key, float] = {}
    tie = 1

    while pq:
        g, _, state, path, tmod = heapq.heappop(pq)

        k = make_key(state, tmod)
        if g >= best_g.get(k, float("inf")):
            continue
        best_g[k] = g

        if state.is_goal_state():
            return path

        for action, step_cost, next_state in state.get_successors(toward_walls=allow_wait(state)):
            if next_state.is_collision_state():
                continue
            if avoid_enemy_next_position(next_state):
                continue

            ng = g + step_cost
            nt = (tmod + 1) % period
            nk = make_key(next_state, nt)
            if ng < best_g.get(nk, float("inf")):
                heapq.heappush(pq, (ng, tie, next_state, path + [action], nt))
                tie += 1

    return None
