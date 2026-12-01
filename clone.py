"""Behavior cloning of the scripted expert with the ego-centered policy, then held-out evaluation.

With --dagger N the cloned policy then plays N rounds itself. The expert labels every frame
it visits, and training continues on the growing dataset (DAgger, Ross et al. 2011).
"""
import argparse
import copy

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from collect_data import DATA, Teacher
from ego_policy import EgoPolicy
from evaluate import EVAL_SEEDS, REPEAT, evaluate
from train_ppo import RUNS
from visual_env import PALETTE, VisualSnake

BATCH = 256
DAGGER_EPISODES = 100  # per round
DAGGER_STEPS = 1800    # env steps per episode, 30 s of game time


def load(split):
    """Frames, cloning targets and a flag for the rows where the target is a turn.

    The target is the direction to hold, pressed at every step. The game ignores a press
    in the current direction, so this plays like the expert and needs no memory.
    """
    d = np.load(DATA / f"{split}.npz")
    keep = ~d["terminal"]
    turn = d["target"] != d["direction"] + 1
    return torch.tensor(d["frame"][keep]), torch.tensor(d["target"][keep]), torch.tensor(turn[keep])


def to_index(frame):
    """RGB frame of the env to palette indices (80, 80)."""
    return (frame[:, :, None] == PALETTE).all(-1).argmax(-1).astype(np.uint8)


class Agent:
    """Plays from the current frame only."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self, seed):
        pass

    @torch.no_grad()
    def act(self, frame):
        return int(self.policy(torch.tensor(to_index(frame))[None])[0].argmax(1))


def play_and_label(policy, seeds):
    """The policy plays, and the expert says which direction it would take in every visited frame."""
    env = VisualSnake(gym.make("Snake-v0", max_steps=DAGGER_STEPS), p_random=0.5, repeat=REPEAT)
    agent = Agent(copy.deepcopy(policy).cpu().eval())
    frames, targets, food, wrong = [], [], 0, 0
    for seed in seeds:
        frame, info = env.reset(seed=seed)
        teacher, done = Teacher(), False
        while not done:
            frames.append(to_index(frame))
            targets.append(teacher.act(env.unwrapped.game))
            action = agent.act(frame)
            wrong += action != targets[-1]
            frame, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        food += info["score"]
    env.close()
    return torch.tensor(np.array(frames)), torch.tensor(targets), food / len(seeds), wrong / len(frames)


def train(use_rbf, steps, dagger, episodes, device, seed):
    torch.manual_seed(seed)
    name = f"clone_{'rbf' if use_rbf else 'raw'}"
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "w")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    frames, target, _ = load("train")
    val_frames, val_target, val_turn = load("val")
    spread = torch.linspace(0, len(val_frames) - 1, 20 * BATCH).long()  # rows from all validation episodes
    val_frames, val_target, val_turn = val_frames[spread], val_target[spread], val_turn[spread]
    policy = EgoPolicy(use_rbf).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    def fit(steps):
        for step in range(1, steps + 1):
            index = torch.randint(len(frames), (BATCH,))
            logits, _ = policy(frames[index].to(device))
            loss = F.cross_entropy(logits, target[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 500 == 0 or step == steps:
                policy.eval()
                hits = []
                with torch.no_grad():
                    for start in range(0, len(val_frames), BATCH):
                        logits, _ = policy(val_frames[start:start + BATCH].to(device))
                        hits.append(logits.argmax(1).cpu() == val_target[start:start + BATCH])
                policy.train()
                hits = torch.cat(hits)
                say(f"{step:6d}  loss {loss.item():.3f}  val accuracy {hits.float().mean().item():.3f}  "
                    f"on turn rows {hits[val_turn].float().mean().item():.3f}  "
                    f"on straight rows {hits[~val_turn].float().mean().item():.3f}")

    fit(steps)
    for round in range(1, dagger + 1):
        seeds = range(50000 + 1000 * round, 50000 + 1000 * round + DAGGER_EPISODES)
        new_frames, new_target, food, wrong = play_and_label(policy, seeds)
        frames, target = torch.cat([frames, new_frames]), torch.cat([target, new_target])
        say(f"dagger round {round}: the policy ate {food:.2f} per episode, {len(new_frames)} new frames, "
            f"disagreed with the expert on {wrong:.3f} of them, {len(frames)} frames in total")
        fit(steps // 2)
    torch.save(policy.state_dict(), run / "policy.pt")
    log.close()
    evaluate(Agent(policy.cpu().eval()), name, seeds=EVAL_SEEDS[:episodes])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="feed normalized RGB instead of RBF features")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--dagger", type=int, default=0, help="rounds of playing and relabeling")
    parser.add_argument("--episodes", type=int, default=20, help="held-out episodes per start protocol")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(not args.raw, args.steps, args.dagger, args.episodes, args.device, args.seed)
