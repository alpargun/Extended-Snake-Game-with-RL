"""Records labeled episodes for perception, the world model and cloning. Splits use different seeds."""
import copy
import json
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np

from evaluate import REPEAT
from snake import DIRECTIONS
from visual_env import PALETTE, VisualSnake

DATA = Path(__file__).with_name("data")
# many short episodes: every episode has a new maze and new food positions
SPLITS = {"train": range(20000, 21500), "val": range(30000, 30150), "test": range(40000, 40150)}
EPISODE_STEPS = 300  # env steps
MODES = ("expert", "noisy", "wander", "wander")  # one per episode, in turn
ACTIONS = (None, "up", "down", "left", "right")
KINDS = (None, "wall", "body", "boundary")  # collision label ids 0-3


class Expert:
    """Scripted player with simulator access: follows a shortest free path to the food."""

    def __init__(self):
        self.key = self.target = None

    def act(self, game):
        key = (game.snake[0], game.food)
        if key != self.key:  # plan again after every cell move
            self.key, self.target = key, self.plan(game, game.direction)
        if self.target is None or self.target == game.direction:
            return 0
        (dx, dy), (tx, ty) = DIRECTIONS[game.direction], DIRECTIONS[self.target]
        if dx * tx + dy * ty == 0:
            return ACTIONS.index(self.target)
        return ACTIONS.index("up" if dx else "left")  # a reversal takes two turns

    def plan(self, game, straight):
        """Direction of the first cell on a shortest path. Ties go to the direction called straight."""
        (hx, hy), blocked = game.snake[0], game.walls | game.occupied
        names = [straight] + [d for d in DIRECTIONS if d != straight]
        first, queue = {}, deque()
        for name in names:
            cell = hx + DIRECTIONS[name][0], hy + DIRECTIONS[name][1]
            if game.inside(cell) and cell not in blocked:
                first[cell] = name
                queue.append(cell)
        while queue:
            x, y = cell = queue.popleft()
            if cell == game.food:
                return first[cell]
            for dx, dy in DIRECTIONS.values():
                nxt = x + dx, y + dy
                if game.inside(nxt) and nxt not in blocked and nxt not in first:
                    first[nxt] = first[cell]
                    queue.append(nxt)
        return next(iter(first.values()), None)  # no path: any free neighbor


class Teacher(Expert):
    """Labels a state with the direction to hold, as an action id.

    Ties go to the direction the head last moved in, so the label depends only on what
    the frame shows and not on a turn that was pressed but has not moved the head yet.
    """

    def act(self, game):
        key = (game.snake[0], game.food)
        if key != self.key:
            (hx, hy), (nx, ny) = game.snake[0], game.snake[1]
            moving = next(name for name, d in DIRECTIONS.items() if d == (hx - nx, hy - ny))
            self.key, self.target = key, self.plan(game, moving) or moving
        return ACTIONS.index(self.target)


def collision_ahead(game, steps=3):
    """Collision kind within the next env steps without steering, from a cloned game."""
    # walls and reachable cells never change during an episode, so the clone shares them
    sim = copy.deepcopy(game, {id(game.walls): game.walls, id(game.reachable): game.reachable})
    for _ in range(steps):
        sim.step(None)
    return KINDS.index(sim.collision_kind)


def collect(seeds):
    """Row t holds frame t, the action that led to it, its reward and the labels of state t."""
    env = VisualSnake(gym.make("Snake-v0", max_steps=EPISODE_STEPS), p_random=0.5, repeat=REPEAT)
    rows = []
    for i, seed in enumerate(seeds):
        mode, rng, expert, teacher = MODES[i % len(MODES)], np.random.default_rng(seed), Expert(), Teacher()
        frame, info = env.reset(seed=seed)
        action, reward, first, terminated, done = 0, 0.0, True, False, False
        while True:
            game = env.unwrapped.game
            best = 0 if terminated else expert.act(game)
            rows.append(dict(
                frame=(frame[:, :, None] == PALETTE).all(-1).argmax(-1).astype(np.uint8),  # palette index per cell
                action=action, reward=reward, first=first, terminal=terminated, expert=best,
                target=0 if terminated else teacher.act(game),
                head=info["head"], direction=info["direction"], speed=info["speed"],
                accel=info["accel"], collision=collision_ahead(game), seed=seed))
            if done:
                break
            if mode == "expert":
                action = best
            elif mode == "noisy":
                action = int(rng.integers(5)) if rng.random() < 0.1 else best
            else:
                action = int(rng.integers(1, 5)) if rng.random() < 0.02 else 0
            frame, reward, terminated, truncated, info = env.step(action)
            first, done = False, terminated or truncated
    env.close()
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    stats = {}
    for split, seeds in SPLITS.items():
        data = collect(seeds)
        np.savez_compressed(DATA / f"{split}.npz", **data)
        risk = data["collision"][~data["terminal"]]
        stats[split] = dict(
            episodes=len(seeds), seeds=[seeds[0], seeds[-1]], frames=len(data["frame"]),
            food=float(data["reward"][data["reward"] > 0].sum()),
            speed_max=float(data["speed"].max()), speed_mean=float(data["speed"].mean()),
            collision_labels={str(kind): int((risk == k).sum()) for k, kind in enumerate(KINDS)})
        print(split, stats[split])
    (DATA / "stats.json").write_text(json.dumps(stats, indent=2))
