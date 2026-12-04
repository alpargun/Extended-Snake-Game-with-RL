"""Plays a cloned policy next to the expert's labels and reports where it disagrees and how it dies."""
import argparse
from collections import Counter

import gymnasium as gym
import numpy as np
import torch

from clone import Agent
from collect_data import Teacher
from ego_policy import LOCAL, EgoPolicy
from evaluate import MAX_STEPS, REPEAT
from train_ppo import RUNS
from visual_env import VisualSnake

SEEDS = range(60000, 60060)  # not used for training or for the held-out evaluation
RECENT = 30                  # steps before a death that count as leading up to it


def main(run):
    policy = EgoPolicy(use_rbf="raw" not in run, pool=4 if "pool4" in run else 8)
    policy.load_state_dict(torch.load(RUNS / run / "policy.pt", map_location="cpu"))
    agent = Agent(policy.eval())
    env = VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=0.5, repeat=REPEAT)
    steps = []   # (agrees with the expert, food in the local view, speed, snake length)
    deaths = []  # (kind, speed, snake length, share of the last RECENT steps that disagreed)
    food = 0
    for seed in SEEDS:
        frame, info = env.reset(seed=seed)
        teacher, done, start = Teacher(), False, len(steps)
        while not done:
            game = env.unwrapped.game
            (hx, hy), (fx, fy) = game.snake[0], game.food
            action = agent.act(frame)
            steps.append((action == teacher.act(game), max(abs(hx - fx), abs(hy - fy)) <= LOCAL, info["speed"], info["length"]))
            frame, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        food += info["score"]
        if terminated:
            recent = [not step[0] for step in steps[max(start, len(steps) - RECENT):]]
            deaths.append((info["collision"], info["speed"], info["length"], float(np.mean(recent))))

    agree, near, speed, length = (np.array(column) for column in zip(*steps))
    lines = [f"{run}: {len(SEEDS)} episodes, {food / len(SEEDS):.2f} food per episode, {len(deaths)} deaths",
             f"disagrees with the expert on {1 - agree.mean():.3f} of {len(agree)} steps",
             f"  food inside the local view: {1 - agree[near].mean():.3f} ({near.mean():.2f} of steps)",
             f"  food outside the local view: {1 - agree[~near].mean():.3f}"]
    for low, high in ((0, 6), (6, 9), (9, 12), (12, 99)):
        part = (speed >= low) & (speed < high)
        if part.any():
            lines.append(f"  speed {low} to {high} cells/s: {1 - agree[part].mean():.3f} ({part.mean():.2f} of steps)")
    for low, high in ((0, 26), (26, 66), (66, 106), (106, 9999)):
        part = (length >= low) & (length < high)
        if part.any():
            lines.append(f"  snake length {low} to {high - 1}: {1 - agree[part].mean():.3f} ({part.mean():.2f} of steps)")
    lines.append(f"mean speed over all steps {speed.mean():.1f} cells/s")
    for kind, count in Counter(d[0] for d in deaths).most_common():
        part = [d for d in deaths if d[0] == kind]
        lines.append(f"{kind}: {count} deaths, speed at death {np.mean([d[1] for d in part]):.1f} cells/s, "
                     f"snake length {np.mean([d[2] for d in part]):.0f}, "
                     f"disagreed in the last {RECENT} steps before {np.mean([d[3] > 0 for d in part]):.2f} of them")
    text = "\n".join(lines)
    print(text)
    (RUNS / run / "diagnosis.txt").write_text(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="clone_rbf")
    args = parser.parse_args()
    main(args.run)
