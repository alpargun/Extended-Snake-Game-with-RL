"""Behavior cloning of the scripted expert on the frozen world-model state, then held-out evaluation."""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from collect_data import DATA
from conv_world_model import CHANNELS, ConvWorldModel, sample_batch, window_starts
from evaluate import EVAL_SEEDS, evaluate
from train_ppo import RUNS
from visual_env import PALETTE
from world_model import load

BURN_IN = 8  # first steps of a window, where the state has no history yet


def make_policy():
    """Action logits from the 10x10 world-model state."""
    return nn.Sequential(
        nn.Conv2d(CHANNELS, 32, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(),
        nn.Linear(32 * 25, 256), nn.SiLU(), nn.Linear(256, 5))


def filter_states(model, frames, actions):
    """World-model states after seeing each frame, shape (B, T, C, 10, 10)."""
    B, T = actions.shape
    with torch.no_grad():
        embed = model.embed(frames.flatten(0, 1)).view(B, T, CHANNELS, 10, 10)
        h = torch.zeros(B, CHANNELS, 10, 10, device=embed.device)
        states = []
        for t in range(T):
            _, h = model.step(h, actions[:, t], embed[:, t])
            states.append(h)
    return torch.stack(states, 1)


class Agent:
    """Plays from frames only: the world model tracks the state, the policy picks the action."""

    def __init__(self, model, policy):
        self.model, self.policy = model, policy

    def reset(self, seed):
        self.h = torch.zeros(1, CHANNELS, 10, 10)
        self.action = 0

    @torch.no_grad()
    def act(self, frame):
        index = torch.tensor((frame[:, :, None] == PALETTE).all(-1).argmax(-1))[None]
        _, self.h = self.model.step(self.h, torch.tensor([self.action]), self.model.embed(index))
        self.action = int(self.policy(self.h).argmax(1))
        return self.action


def train(objective, steps, episodes, device, seed):
    torch.manual_seed(seed)
    model = ConvWorldModel(objective)
    model.load_state_dict(torch.load(RUNS / f"conv_world_model_{objective}" / "model.pt", map_location="cpu"))
    model.eval().to(device)
    policy = make_policy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    data = load("train")
    # The expert presses a turn once and then nothing, which depends on what it pressed before.
    # The cloning target is the direction it wants to go, pressed at every step: the game
    # ignores a press in the current direction, so this plays the same and needs no memory.
    expert = torch.tensor(np.load(DATA / "train.npz")["expert"])
    data["expert"] = torch.where(expert != 0, expert, data["direction"] + 1)
    starts = window_starts(data)
    for step in range(1, steps + 1):
        batch = sample_batch(data, starts, device)
        states = filter_states(model, batch["frame"], batch["action"])[:, BURN_IN:].flatten(0, 1)
        target = batch["expert"][:, BURN_IN:].flatten()
        logits = policy(states)
        loss = F.cross_entropy(logits, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            accuracy = (logits.argmax(1) == target).float().mean().item()
            print(f"{step:6d}  loss {loss.item():.3f}  accuracy {accuracy:.3f}", flush=True)

    run = RUNS / f"clone_{objective}"
    run.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), run / "policy.pt")
    evaluate(Agent(model.cpu(), policy.cpu()), f"clone_{objective}", seeds=EVAL_SEEDS[:episodes])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=["recon", "jepa"], default="recon")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--episodes", type=int, default=20, help="held-out episodes per start protocol")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.objective, args.steps, args.episodes, args.device, args.seed)
