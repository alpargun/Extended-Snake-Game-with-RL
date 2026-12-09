"""Data for the world model at one step per cell move, played by the cloned policy with some random turns.

The agent still acts every 1/60 s. A row is stored each time the head enters a new cell.
Row t holds the frame then, the move that led to it (action id 1-4, 0 in the first row),
its reward (+1 food, -1 death) and whether the episode ended with it. It also holds, for each
of the four directions, whether moving there next would end the game, read from the simulator.
"""
import argparse
import json

import gymnasium as gym
import numpy as np
import torch

from clone import to_index
from collect_data import DATA, Teacher
from ego_policy import EgoPolicy
from evaluate import MAX_STEPS
from snake import DIRECTIONS
from train_ppo import RUNS
from visual_env import VisualSnake

SPLITS = {"train": range(70000, 70200), "val": range(71000, 71030), "test": range(72000, 72030)}
NOISE = (0.0, 0.05, 0.1)  # chance per cell move to hold a random direction, cycled over the episodes
POLICY = "clone_rbf_sym_pool4"  # E42
NAMES = list(DIRECTIONS)


def deadly(game):
    """For each direction: does the next move there end the game? A press opposite to the motion is ignored."""
    (x, y), (dx, dy) = game.snake[0], DIRECTIONS[game.direction]
    out = []
    for name in NAMES:
        mx, my = DIRECTIONS[name]
        if mx * dx + my * dy == -1:
            mx, my = dx, dy
        cell = x + mx, y + my
        # same rule as SnakeGame._move: the tail cell is free unless the snake grows
        growing = game.pending_growth > 0 or cell == game.food
        out.append(not game.inside(cell) or cell in game.walls or
                   (cell in game.occupied and (growing or cell != game.snake[-1])))
    return out


@torch.no_grad()
def play(policy, seeds, device):
    envs = [VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=0.5) for _ in seeds]
    frames = [to_index(env.reset(seed=seed)[0]) for env, seed in zip(envs, seeds)]
    rngs = [np.random.default_rng(seed) for seed in seeds]
    teachers = [Teacher() for _ in seeds]
    held = [None] * len(seeds)  # a random direction, kept until the next cell move
    steps = [0] * len(seeds)
    rows = [[] for _ in seeds]

    def store(i, action, reward, first, terminal):
        game = envs[i].unwrapped.game
        rows[i].append(dict(frame=frames[i], action=action, reward=reward, first=first, terminal=terminal,
                            steps=steps[i], head=game.snake[0], speed=game.speed, length=len(game.snake),
                            expert=0 if terminal else teachers[i].act(game), noise=NOISE[i % len(NOISE)],
                            deadly=[False] * 4 if terminal else deadly(game),
                            seed=seeds[i]))

    for i in range(len(seeds)):
        store(i, 0, 0, True, False)
    running = list(range(len(seeds)))
    while running:
        logits, _ = policy(torch.tensor(np.stack([frames[i] for i in running])).to(device))
        for i, action in zip(list(running), logits.argmax(1).tolist()):
            if held[i] is not None:
                action = held[i]
            game = envs[i].unwrapped.game
            head, score = game.snake[0], game.score
            frame, _, terminated, truncated, _ = envs[i].step(action)
            frames[i] = to_index(frame)
            steps[i] += 1
            if game.snake[0] != head or terminated:
                # game.direction is the direction of this move, also when it ended in a collision
                store(i, NAMES.index(game.direction) + 1, game.score - score - int(terminated), False, terminated)
                steps[i] = 0
                held[i] = int(rngs[i].integers(1, 5)) if rngs[i].random() < NOISE[i % len(NOISE)] else None
            if terminated or truncated:
                running.remove(i)
    return [row for episode in rows for row in episode]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    policy = EgoPolicy(True, pool=4)
    policy.load_state_dict(torch.load(RUNS / POLICY / "policy.pt", map_location="cpu"))
    policy = policy.to(args.device).eval()
    stats = {}
    for split, seeds in SPLITS.items():
        rows = []
        for start in range(0, len(seeds), 100):  # 100 episodes side by side
            rows += play(policy, seeds[start:start + 100], args.device)
        data = {key: np.array([row[key] for row in rows]) for key in rows[0]}
        np.savez_compressed(DATA / f"cells_{split}.npz", **data)
        jumps = np.abs(np.diff(data["head"], axis=0)).sum(1)[~data["first"][1:] & ~data["terminal"][1:]]
        stats[split] = dict(episodes=len(seeds), rows=len(rows), food=int((data["reward"] > 0).sum()),
                            deaths=int(data["terminal"].sum()), max_length=int(data["length"].max()),
                            moves_over_one_cell=int((jumps > 1).sum()))
        print(split, stats[split], flush=True)
    (DATA / "cells_stats.json").write_text(json.dumps(stats, indent=2))
