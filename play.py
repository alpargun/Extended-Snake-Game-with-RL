"""Reloads a saved policy and plays held-out episodes with it.

Examples:
  uv run python play.py clone_rbf_sym_pool4                 evaluate on the 50 held-out seeds
  uv run python play.py ppo_ego_rbf_sym_pool4_seed0 --episodes 10
  uv run python play.py clone_rbf_sym_pool4 --gif 10003     save one episode as a GIF for the video
  uv run python play.py clone_rbf_sym_pool4 --folder runs_v1/final_snapshot

A cloned policy is runs/<run>/policy.pt, a PPO policy runs/<run>/model.zip
(or a checkpoint: --checkpoint model_2000000_steps).
"""
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from stable_baselines3 import PPO

from cell_ppo import CellPPOAgent
from clone import Agent
from ego_policy import EgoPolicy
from evaluate import EVAL_SEEDS, MAX_STEPS, evaluate
from finetune_ppo import PPOAgent
from train_ppo import StackedPolicy
from visual_env import VisualSnake


def load(folder, run, checkpoint):
    path = Path(folder) / run
    if (path / "policy.pt").exists():  # cloned ego-centered policy
        pool = 2 if "pool2" in run else (4 if "pool4" in run else 8)
        arch = "resnet" if "resnet" in run else "cnn"
        pre_pool = "prepool" in run
        policy = EgoPolicy(use_rbf="raw" not in run, pool=pool, pre_pool=pre_pool, arch=arch)
        policy.load_state_dict(torch.load(path / "policy.pt", map_location="cpu"))
        return Agent(policy.eval())
    model = PPO.load(path / checkpoint, device="cpu")
    if "cell_ppo" in run:
        return CellPPOAgent(model)
    return PPOAgent(model) if "ego" in run else StackedPolicy(model)  # frame-stack PPO needs its frame history


def record(agent, seed, random_start, out):
    """Plays one episode at 60 Hz and saves every second frame, enlarged 6 times."""
    env = VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=float(random_start))
    frame, info = env.reset(seed=seed)
    agent.reset(seed)
    frames, done = [frame], False
    while not done:
        frame, _, terminated, truncated, info = env.step(agent.act(frame))
        frames.append(frame)
        done = terminated or truncated
    images = [Image.fromarray(np.kron(f, np.ones((6, 6, 1), np.uint8))) for f in frames[::2]]
    images[0].save(out, save_all=True, append_images=images[1:], duration=33, loop=0)
    print(f"seed {seed}: food {info['score']}, {info['steps'] / 60:.1f} s, "
          f"end {info['collision'] or 'timeout'}, saved {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="folder name of the run, e.g. clone_rbf_sym_pool4")
    parser.add_argument("--folder", default="runs")
    parser.add_argument("--checkpoint", default="model", help="PPO only: file name without .zip")
    parser.add_argument("--episodes", type=int, default=50, help="held-out episodes per start protocol")
    parser.add_argument("--gif", type=int, default=None, help="record the episode of this maze seed instead")
    parser.add_argument("--random-start", action="store_true", help="with --gif: random start and length")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    agent = load(args.folder, args.run, args.checkpoint)
    if args.gif is None:
        evaluate(agent, f"replay_{args.run}", seeds=EVAL_SEEDS[:args.episodes])
    else:
        Path("videos").mkdir(exist_ok=True)
        record(agent, args.gif, args.random_start, f"videos/{args.run}_seed{args.gif}.gif")
