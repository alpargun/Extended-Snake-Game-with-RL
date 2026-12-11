"""Space-aware scripted teacher (SafeTeacher) and 50-seed CPU benchmark.

Improves on the myopic BFS Teacher by:
1. Preferring straight moves along shortest paths to avoid unnecessary turn braking.
2. Checking whether following the shortest path to food leaves the virtual snake with
   either a path to its tail or enough reachable open space for its new length.
3. Falling back to the safest open neighbor (preferring tail reachability, largest
   flood-fill area, and straight motion) when the food lies in a trap.
"""
import csv
import time
from collections import deque

import gymnasium as gym

from collect_data import ACTIONS, Teacher
from evaluate import EVAL_SEEDS, MAX_STEPS, PROTOCOLS, REPEAT, RESULTS, summarize
from snake import DIRECTIONS
from visual_env import VisualSnake


def _flood_fill_safe(start, blocked, size, tail, cap):
    """Return (tail_reachable, area_capped) starting from start."""
    visited = {start}
    queue = deque([start])
    tail_ok = (start == tail)
    while queue:
        x, y = queue.popleft()
        if len(visited) >= cap:
            return tail_ok, len(visited)
        for dx, dy in DIRECTIONS.values():
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size:
                nxt = (nx, ny)
                if nxt == tail:
                    tail_ok = True
                    return True, len(visited)
                if nxt not in blocked and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return tail_ok, len(visited)


class SafeTeacher(Teacher):
    """Labels a state with the direction to hold, avoiding self-enclosure traps."""

    def _shortest_path(self, game, straight, blocked):
        """BFS to food returning list of cells from first step to food, preferring straight moves."""
        hx, hy = game.snake[0]
        food = game.food
        if food is None:
            return None
        size = game.config.size
        names = [straight] + [d for d in DIRECTIONS if d != straight]
        parent = {}
        move_dir = {}
        queue = deque()
        for name in names:
            dx, dy = DIRECTIONS[name]
            cell = (hx + dx, hy + dy)
            if 0 <= cell[0] < size and 0 <= cell[1] < size and cell not in blocked:
                parent[cell] = None
                move_dir[cell] = name
                if cell == food:
                    return [cell]
                queue.append(cell)
        while queue:
            cell = queue.popleft()
            x, y = cell
            cur_dir = move_dir[cell]
            # Expand continuing straight first so paths have fewer turns and less braking.
            order = (cur_dir,) + tuple(d for d in DIRECTIONS if d != cur_dir)
            for name in order:
                dx, dy = DIRECTIONS[name]
                nx, ny = x + dx, y + dy
                if 0 <= nx < size and 0 <= ny < size:
                    nxt = (nx, ny)
                    if nxt not in blocked and nxt not in parent:
                        parent[nxt] = cell
                        move_dir[nxt] = name
                        if nxt == food:
                            path = [nxt]
                            cur = cell
                            while cur is not None:
                                path.append(cur)
                                cur = parent[cur]
                            path.reverse()
                            return path
                        queue.append(nxt)
        return None

    def plan(self, game, straight):
        hx, hy = game.snake[0]
        size = game.config.size
        walls = game.walls
        blocked = walls | game.occupied
        # Allow stepping into the current tail if the snake is not growing on this move.
        if game.pending_growth == 0 and len(game.snake) > 1:
            blocked = blocked - {game.snake[-1]}

        path = self._shortest_path(game, straight, blocked)
        if path is not None:
            # For short snakes, self-enclosure is rare; skip expensive virtual check.
            if len(game.snake) < 30:
                dx, dy = path[0][0] - hx, path[0][1] - hy
                return next(name for name, d in DIRECTIONS.items() if d == (dx, dy))

            # Simulate the virtual snake after following path and eating the food.
            steps = len(path)
            total_growth = game.pending_growth + game.config.growth
            new_len = len(game.snake) + min(steps, total_growth)
            full = list(reversed(path)) + list(game.snake)
            new_snake = full[:new_len]
            new_occupied = set(new_snake)
            new_tail = new_snake[-1]
            v_blocked = walls | new_occupied
            cap = min(new_len + 20, 300)
            tail_ok, area = _flood_fill_safe(path[-1], v_blocked, size, new_tail, cap)
            if tail_ok or area >= cap:
                dx, dy = path[0][0] - hx, path[0][1] - hy
                return next(name for name, d in DIRECTIONS.items() if d == (dx, dy))

        # Fallback: pick the safest open neighbor (prefer tail reachability, area, straight).
        tail = game.snake[-1]
        cap = min(len(game.snake) + 25, 350)
        best_score = None
        best_dir = None
        names = [straight] + [d for d in DIRECTIONS if d != straight]
        for name in names:
            dx, dy = DIRECTIONS[name]
            cell = (hx + dx, hy + dy)
            if not (0 <= cell[0] < size and 0 <= cell[1] < size) or cell in blocked:
                continue
            n_blocked = blocked | {cell}
            tail_ok, area = _flood_fill_safe(cell, n_blocked, size, tail, cap)
            safe = tail_ok or area >= cap
            dist_tail = abs(cell[0] - tail[0]) + abs(cell[1] - tail[1])
            score = (1 if safe else 0, area, 1 if name == straight else 0, -dist_tail)
            if best_score is None or score > best_score:
                best_score = score
                best_dir = name
        return best_dir


def main():
    t0 = time.time()
    rows = []
    for protocol, p_random in PROTOCOLS.items():
        env = VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=p_random, repeat=REPEAT)
        for seed in EVAL_SEEDS:
            _, info = env.reset(seed=seed)
            teacher = SafeTeacher()
            start_length, ret, done = info["length"], 0.0, False
            while not done:
                action = teacher.act(env.unwrapped.game)
                _, reward, terminated, truncated, info = env.step(action)
                ret += reward
                done = terminated or truncated
            end = info["collision"] or ("timeout" if truncated else "filled")
            rows.append(dict(method="safe_expert", protocol=protocol, seed=seed, start_length=start_length,
                             food=info["score"], ret=ret, time_s=info["steps"] / 60, end=end))
        env.close()

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "safe_expert.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Evaluated SafeTeacher in {time.time() - t0:.1f}s")
    summarize(rows)


if __name__ == "__main__":
    main()
