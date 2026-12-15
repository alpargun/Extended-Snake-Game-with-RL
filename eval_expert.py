"""Held-out evaluation of the scripted BFS expert (Teacher) on the 50 reference seeds."""
import csv
import gymnasium as gym

from collect_data import Teacher
from evaluate import EVAL_SEEDS, MAX_STEPS, PROTOCOLS, REPEAT, RESULTS, summarize
from visual_env import VisualSnake


def main():
    rows = []
    for protocol, p_random in PROTOCOLS.items():
        env = VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=p_random, repeat=REPEAT)
        for seed in EVAL_SEEDS:
            _, info = env.reset(seed=seed)
            teacher = Teacher()
            start_length, ret, done = info["length"], 0.0, False
            while not done:
                action = teacher.act(env.unwrapped.game)
                _, reward, terminated, truncated, info = env.step(action)
                ret += reward
                done = terminated or truncated
            end = info["collision"] or ("timeout" if truncated else "filled")
            rows.append(dict(method="expert", protocol=protocol, seed=seed, start_length=start_length,
                             food=info["score"], ret=ret, time_s=info["steps"] / 60, end=end))
        env.close()

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "expert.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)


if __name__ == "__main__":
    main()
