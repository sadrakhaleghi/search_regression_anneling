def dls(initial_state, limit=1000):
    """
    Depth-Limited Search with tri-state returns internally:
      - FOUND: returns plan
      - CUTOFF: hit depth limit but might find deeper
      - FAILURE: no solution in this branch
    Enemy/time-aware: include time phase (tmod) ONLY when we 'wait' (no move).
    """

    # ---------- helpers ----------
    def manhattan(a, b): return abs(a[0]-b[0]) + abs(a[1]-b[1])

    def enemy_period(s):
        path = s.get_enemy_path()
        return max(1, len(path) if path is not None else 0)

    def allow_wait(s):
        enext = s.get_enemy_next_position()
        return (enext is not None) and (manhattan(s.get_agent_position(), enext) <= 1)

    def state_key(s, remaining, tmod, moved):
        pos = s.get_agent_position()

        return (pos, remaining, -1 if moved else tmod)

    # ---------- init ----------
    period = enemy_period(initial_state)
    remaining0 = frozenset(initial_state.get_targets_positions())
    on_path = set()

    # ---------- recursive core ----------
    def recurse(state, remaining, depth, tmod):
        # Goal?
        if not remaining:
            return "FOUND", []

        # Depth cutoff?
        if depth == 0:
            return "CUTOFF", None

        cur_key = (state.get_agent_position(), remaining, tmod)
        if cur_key in on_path:
            return "FAILURE", None
        on_path.add(cur_key)

        cutoff_seen = False
        wait_flag = allow_wait(state)

        for action, step_cost, nxt in state.get_successors(toward_walls=wait_flag):
            if nxt.is_collision_state():
                continue

            pos_now = state.get_agent_position()
            pos_nxt = nxt.get_agent_position()
            moved = (pos_nxt != pos_now)

            # update goals
            next_remaining = remaining - {pos_nxt} if (pos_nxt in remaining) else remaining

            next_tmod = (tmod + 1) % period
            next_key = state_key(nxt, next_remaining, next_tmod, moved)
            if next_key in on_path:
                continue

            on_path.add(next_key)
            status, plan = recurse(nxt, next_remaining, depth - 1, next_tmod)
            on_path.remove(next_key)

            if status == "FOUND":
                on_path.remove(cur_key)
                return "FOUND", [action] + plan
            if status == "CUTOFF":
                cutoff_seen = True

        on_path.remove(cur_key)
        return ("CUTOFF", None) if cutoff_seen else ("FAILURE", None)

    status, plan = recurse(initial_state, remaining0, limit, 0)
    return plan if status == "FOUND" else None
