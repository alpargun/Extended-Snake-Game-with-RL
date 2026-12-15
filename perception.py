"""Supervised perception on RBF features: a PPO encoder learns the simulator labels.

Labels: head position, direction, speed, acceleration and the collision within 3 steps.
Default: the frame-stack encoder, the starting point of train_ppo.py --pretrained.
With --ego: the ego-centered network on single or stacked frames, for finetune_ppo.py --perception.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from collect_data import DATA, KINDS
from ego_policy import EgoPolicy
from rbf import RBF
from train_ppo import N_STACK, RUNS, Encoder
from visual_env import PALETTE

BATCH = 128
HEADS = dict(head=2, direction=4, speed=1, accel=1, collision=len(KINDS))


class Perception(nn.Module):
    def __init__(self, ego, n_stack=1, pre_pool=False):
        super().__init__()
        self.ego = ego
        self.n_stack = n_stack
        self.encoder = EgoPolicy(True, n_stack=n_stack, pre_pool=pre_pool) if ego else Encoder(N_STACK, RBF())
        self.heads = nn.ModuleDict({name: nn.Linear(256, size) for name, size in HEADS.items()})

    def features(self, x):
        return self.encoder.features(x) if self.ego else self.encoder(x)

    def forward(self, x):
        z = self.features(x)
        return {name: head(z) for name, head in self.heads.items()}


def load(split):
    d = dict(np.load(DATA / f"{split}.npz"))
    rows = np.arange(len(d["frame"]))
    d["start"] = np.maximum.accumulate(np.where(d["first"], rows, 0))  # first row of the episode
    d["rows"] = rows[~d["terminal"]]
    return d


def batch(d, index, scale, device, ego, n_stack=1):
    """Stacked frames (B, 3k, 80, 80) as the PPO encoder sees them, and the labels.

    With ego: palette-index frame (B, 80, 80) or stacked (B, K, 80, 80) clamped to episode start.
    """
    if ego:
        if n_stack == 1:
            x = torch.tensor(d["frame"][index])
        else:
            starts = d["start"][index]
            stack = [d["frame"][np.maximum(index - back, starts)] for back in range(n_stack - 1, -1, -1)]
            x = torch.tensor(np.stack(stack, 1))
    else:
        frames = []
        for back in range(N_STACK - 1, -1, -1):
            rgb = PALETTE[d["frame"][np.maximum(index - back, 0)]]
            rgb[index - back < d["start"][index]] = 0  # before the episode starts: zeros, as in VecFrameStack
            frames.append(rgb)
        x = torch.tensor(np.stack(frames, 1)).permute(0, 1, 4, 2, 3).reshape(len(index), -1, 80, 80).float()
    y = dict(head=torch.tensor(d["head"][index] / 80, dtype=torch.float32),
             direction=torch.tensor(d["direction"][index]).long(),
             speed=torch.tensor((d["speed"][index] - scale["speed"][0]) / scale["speed"][1], dtype=torch.float32),
             accel=torch.tensor((d["accel"][index] - scale["accel"][0]) / scale["accel"][1], dtype=torch.float32),
             collision=torch.tensor(d["collision"][index]).long())
    return x.to(device), {name: value.to(device) for name, value in y.items()}


def loss_fn(out, y, collision_weights):
    # head targets are in [0, 1], so their error is scaled up to the size of the other terms.
    # smooth L1 for speed and acceleration: braking gives rare values far from the mean
    return (10 * F.mse_loss(out["head"], y["head"]) + F.cross_entropy(out["direction"], y["direction"])
            + F.smooth_l1_loss(out["speed"][:, 0], y["speed"]) + F.smooth_l1_loss(out["accel"][:, 0], y["accel"])
            + F.cross_entropy(out["collision"], y["collision"], weight=collision_weights))


@torch.no_grad()
def metrics(model, d, scale, device, batches=100):
    """Errors in game units on rows spread over the whole split."""
    model.eval()
    rows = d["rows"][np.linspace(0, len(d["rows"]) - 1, batches * BATCH).astype(int)]
    out, fired = {name: [] for name in HEADS}, []
    for start in range(0, len(rows), BATCH):
        z = model.features(batch(d, rows[start:start + BATCH], scale, device, model.ego, model.n_stack)[0])
        fired.append((z > 0).any(0).cpu().numpy())
        for name, head in model.heads.items():
            out[name].append(head(z).cpu().numpy())
    model.train()
    out = {name: np.concatenate(values) for name, values in out.items()}
    head = d["head"][rows]
    result = dict(
        live_units=float(np.any(fired, 0).mean()),  # share of the 256 features that fire on any row
        head_error_cells=float(np.linalg.norm(out["head"] * 80 - head, axis=1).mean()),
        head_error_of_the_mean_cells=float(np.linalg.norm(head.mean(0) - head, axis=1).mean()),
        direction_accuracy=float((out["direction"].argmax(1) == d["direction"][rows]).mean()),
        direction_majority=float(np.bincount(d["direction"][rows]).max() / len(rows)))
    for name, unit in (("speed", "cells_per_s"), ("accel", "cells_per_s2")):
        predicted = out[name][:, 0] * scale[name][1] + scale[name][0]
        result[f"{name}_error_{unit}"] = float(np.abs(predicted - d[name][rows]).mean())
        result[f"{name}_error_of_the_mean_{unit}"] = float(np.abs(scale[name][0] - d[name][rows]).mean())
    risk, predicted = d["collision"][rows], out["collision"].argmax(1)
    result["collision_accuracy"] = float((predicted == risk).mean())
    for k, kind in enumerate(KINDS):
        if (risk == k).any():
            result[f"collision_recall_{kind}"] = float((predicted[risk == k] == k).mean())
        if (predicted == k).any():
            result[f"collision_precision_{kind}"] = float((risk[predicted == k] == k).mean())
        else:
            result[f"collision_precision_{kind}"] = 0.0
    return result


def train(steps, device, seed, ego, n_stack=1, pre_pool=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    suffix = f"{f'_stack{n_stack}' if ego and n_stack > 1 else ''}{'_prepool' if ego and pre_pool else ''}"
    run = RUNS / f"perception_{'ego_rbf' if ego else 'rbf'}{suffix}{f'_seed{seed}' if seed else ''}"
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "w")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    data, val = load("train"), load("val")
    rows = data["rows"]
    scale = {name: (float(data[name][rows].mean()), float(data[name][rows].std())) for name in ("speed", "accel")}
    # collisions are rare: weight the classes by inverse frequency, capped
    counts = np.bincount(data["collision"][rows], minlength=len(KINDS))
    weights = torch.tensor(np.minimum(len(rows) / (len(KINDS) * np.maximum(counts, 1)), 50), dtype=torch.float32)
    say(f"{len(rows)} training rows, collision labels {dict(zip(map(str, KINDS), counts.tolist()))}")

    model = Perception(ego, n_stack=n_stack, pre_pool=pre_pool).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    start = time.time()
    for step in range(1, steps + 1):
        x, y = batch(data, rng.choice(rows, BATCH), scale, device, ego, n_stack)
        loss = loss_fn(model(x), y, weights.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == steps:
            m = metrics(model, val, scale, device, batches=20)
            say(f"{step:6d}  loss {loss.item():.3f}  live units {m['live_units']:.2f}  val: head {m['head_error_cells']:.2f} cells  "
                f"direction {m['direction_accuracy']:.3f}  speed {m['speed_error_cells_per_s']:.2f}  "
                f"accel {m['accel_error_cells_per_s2']:.2f}  collision {m['collision_accuracy']:.3f}")

    train_minutes = (time.time() - start) / 60
    torch.save(model.encoder.state_dict(), run / "encoder.pt")
    result = dict(steps=steps, seed=seed, n_stack=n_stack, pre_pool=pre_pool, train_minutes=train_minutes,
                  scale=scale, test=metrics(model, load("test"), scale, device))
    (run / "metrics.json").write_text(json.dumps(result, indent=2))
    say("test: " + json.dumps(result["test"], indent=2))
    log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ego", action="store_true", help="train the ego-centered network")
    parser.add_argument("--stack", type=int, default=1, help="number of ego-centered frames to stack")
    parser.add_argument("--prepool", action="store_true", help="apply learned color projection before far-view pooling")
    args = parser.parse_args()
    train(args.steps, args.device, args.seed, args.ego, args.stack, args.prepool)
