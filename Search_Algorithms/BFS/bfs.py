from collections import deque

def bfs(initial_state):
    """
    Breadth-First Search tailored to the course env:
    - Avoid expands when enemy is adjacent.
    - Allow 'wait' (toward_walls=True) only if enemy will be adjacent next step.
    - Track visited by (agent_pos, remaining_targets) to cut repeats.
    """
    # ---------- small helpers (kept local to avoid polluting namespace) ----------
    def manhattan(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def state_key(s):
        return (s.get_agent_position(), s.get_targets_frozenset())

    def enemy_too_close(s):
        e = s.get_enemy_position()
        if e is None:
            return False
        return manhattan(s.get_agent_position(), e) <= 1

    def should_allow_wait(s):
        e_next = s.get_enemy_next_position()
        if e_next is None:
            return False
        return manhattan(s.get_agent_position(), e_next) <= 1
    # ---------------------------------------------------------------------------

    if initial_state.is_goal_state():
        return []

    frontier = deque([(initial_state, [])])
    visited = {state_key(initial_state)}

    while frontier:
        state, actions = frontier.popleft()

        # Skip expanding states that are currently in immediate danger
        if enemy_too_close(state):
            continue

        wait_flag = should_allow_wait(state)

        for action, _cost, next_state in state.get_successors(toward_walls=wait_flag):
            if next_state.is_collision_state():
                continue

            k = state_key(next_state)
            if k in visited:
                continue
            visited.add(k)

            new_actions = actions + [action]
            if next_state.is_goal_state():
                return new_actions

            frontier.append((next_state, new_actions))

    return None
