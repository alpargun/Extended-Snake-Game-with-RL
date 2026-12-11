"""Behavior cloning of the scripted expert with the ego-centered policy, then held-out evaluation.

With --dagger N the cloned policy then plays N rounds itself. The expert labels every frame
it visits, and training continues on the growing dataset (DAgger, Ross et al. 2011).
"""
import argparse

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from collect_data import DATA, Teacher
from ego_policy import POOL, EgoPolicy
from safe_teacher import SafeTeacher
from evaluate import EVAL_SEEDS, MAX_STEPS, REPEAT, evaluate
from train_ppo import RUNS
from visual_env import PALETTE, VisualSnake

BATCH = 256
DAGGER_EPISODES = 100  # per round, played in parallel
# what mirroring or transposing the frame does to the action ids (none, up, down, left, right)
MIRRORS = ((1, [0, 2, 1, 3, 4]), (2, [0, 1, 2, 4, 3]))
TRANSPOSE = [0, 3, 4, 1, 2]


def load(split):
    """Frames, cloning targets and a flag for the rows where the target is a turn.

    The target is the direction to hold, pressed at every step. The game ignores a press
    in the current direction, so this plays like the expert and needs no memory.
    """
    d = np.load(DATA / f"{split}.npz")
    # one row per cell move: the steps in between show the same frame and carry the same label
    moved = np.r_[True, (d["head"][1:] != d["head"][:-1]).any(1)] | d["first"]
    keep = ~d["terminal"] & moved
    turn = d["target"] != d["direction"] + 1
    return torch.tensor(d["frame"][keep]), torch.tensor(d["target"][keep]), torch.tensor(turn[keep])


def symmetric(frames, target):
    """A random one of the 8 mirror images and rotations of the board, labels turned with it."""
    for axis, relabel in MIRRORS:
        if torch.rand(()) < 0.5:
            frames, target = frames.flip(axis), torch.tensor(relabel)[target.long()]
    if torch.rand(()) < 0.5:
        frames, target = frames.transpose(1, 2), torch.tensor(TRANSPOSE)[target.long()]
    return frames, target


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


@torch.no_grad()
def play_and_label(policy, seeds, device, teacher_cls=Teacher):
    """The policy plays full episodes, and the expert labels the frames it visits.

    All episodes run side by side with one batched forward pass per step. A frame is
    stored once per cell move, the steps in between show the same picture.
    """
    envs = [VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=0.5, repeat=REPEAT) for _ in seeds]
    current = [to_index(env.reset(seed=seed)[0]) for env, seed in zip(envs, seeds)]
    teachers, seen = [teacher_cls() for _ in seeds], [None] * len(envs)
    running = list(range(len(envs)))
    frames, targets, food, wrong, steps = [], [], 0, 0, 0
    policy.eval()
    while running:
        logits, _ = policy(torch.tensor(np.stack([current[i] for i in running])).to(device))
        for i, action in zip(list(running), logits.argmax(1).tolist()):
            game = envs[i].unwrapped.game
            target = teachers[i].act(game)
            if (game.snake[0], game.food) != seen[i]:
                seen[i] = (game.snake[0], game.food)
                frames.append(current[i])
                targets.append(target)
            wrong += action != target
            steps += 1
            frame, _, terminated, truncated, info = envs[i].step(action)
            current[i] = to_index(frame)
            if terminated or truncated:
                food += info["score"]
                running.remove(i)
    policy.train()
    return torch.tensor(np.array(frames)), torch.tensor(targets), food / len(envs), wrong / steps


def train(use_rbf, steps, dagger, episodes, device, seed, symmetry, pool, pre_pool=False, safe_teacher=False, arch="cnn"):
    torch.manual_seed(seed)
    name = f"clone_{'rbf' if use_rbf else 'raw'}{'_sym' if symmetry else ''}{f'_pool{pool}' if pool != POOL else ''}{'_prepool' if pre_pool else ''}{f'_{arch}' if arch != 'cnn' else ''}{'_safe' if safe_teacher else ''}{f'_seed{seed}' if seed else ''}"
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
    policy = EgoPolicy(use_rbf, pool, pre_pool=pre_pool, arch=arch).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-4) if arch == "resnet" else torch.optim.Adam(policy.parameters(), lr=3e-4)
    total_grad_steps = steps + dagger * (steps // 2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_grad_steps, eta_min=3e-5) if arch == "resnet" else None

    def fit(steps):
        for step in range(1, steps + 1):
            index = torch.randint(len(frames), (BATCH,))
            batch, labels = symmetric(frames[index], target[index]) if symmetry else (frames[index], target[index])
            logits, _ = policy(batch.to(device))
            loss = F.cross_entropy(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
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
    teacher_cls = SafeTeacher if safe_teacher else Teacher
    for round in range(1, dagger + 1):
        first = 50000 + 1000 * round + DAGGER_EPISODES * seed  # each training seed plays other episodes
        seeds = range(first, first + DAGGER_EPISODES)
        new_frames, new_target, food, wrong = play_and_label(policy, seeds, device, teacher_cls=teacher_cls)
        frames, target = torch.cat([frames, new_frames]), torch.cat([target, new_target])
        say(f"dagger round {round}: the policy ate {food:.2f} per episode, {len(new_frames)} new frames, "
            f"disagreed with the expert on {wrong:.3f} of its steps, {len(frames)} frames in total")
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
    parser.add_argument("--symmetry", action="store_true", help="train on random mirror images and rotations")
    parser.add_argument("--pool", type=int, default=POOL, help="max-pooling of the far view")
    parser.add_argument("--prepool", action="store_true", help="apply learned color projection before far-view pooling")
    parser.add_argument("--safe-teacher", action="store_true", help="use space-aware SafeTeacher in DAgger rounds")
    parser.add_argument("--arch", default="cnn", choices=("cnn", "resnet"), help="EgoPolicy architecture")
    args = parser.parse_args()
    train(not args.raw, args.steps, args.dagger, args.episodes, args.device, args.seed, args.symmetry, args.pool, args.prepool, args.safe_teacher, args.arch)
