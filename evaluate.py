"""Held-out evaluation shared by all methods. Run directly for the random baseline."""
import csv
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np

from visual_env import VisualSnake

EVAL_SEEDS = range(10000, 10050)  # never used for training or data collection
PROTOCOLS = {"default": 0.0, "random": 1.0}  # p_random of VisualSnake
MAX_STEPS = 3600  # 60 s of game time
REPEAT = 1  # default env steps per decision (1 = the agent acts at 60 Hz)
RESULTS = Path(__file__).with_name("results")


class RandomPolicy:
    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, frame):
        return int(self.rng.integers(5))


def evaluate(policy, name, seeds=EVAL_SEEDS, max_steps=MAX_STEPS, repeat=REPEAT):
    """Runs every seed under both start protocols. The policy only sees frames."""
    rows = []
    for protocol, p_random in PROTOCOLS.items():
        env = VisualSnake(gym.make("Snake-v0", max_steps=max_steps), p_random=p_random, repeat=repeat)
        for seed in seeds:
            frame, info = env.reset(seed=seed)
            policy.reset(seed)
            start_length, ret, done = info["length"], 0.0, False
            while not done:
                frame, reward, terminated, truncated, info = env.step(policy.act(frame))
                ret += reward
                done = terminated or truncated
            end = info["collision"] or ("timeout" if truncated else "filled")
            rows.append(dict(method=name, protocol=protocol, seed=seed, start_length=start_length,
                             food=info["score"], ret=ret, time_s=info["steps"] / 60, end=end))
        env.close()

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)
    return rows


def summarize(rows):
    for protocol in PROTOCOLS:
        r = [x for x in rows if x["protocol"] == protocol]
        lengths = [x["start_length"] for x in r]
        print(f"{r[0]['method']} | {protocol} start | {len(r)} episodes | "
              f"start length {min(lengths)}-{max(lengths)}, mean {np.mean(lengths):.1f}")
        for key in ("food", "ret", "time_s"):
            values = [x[key] for x in r]
            print(f"  {key}: {np.mean(values):.2f} +- {np.std(values):.2f}")
        print("  end:", dict(Counter(x["end"] for x in r)))


if __name__ == "__main__":
    evaluate(RandomPolicy(), "random")
