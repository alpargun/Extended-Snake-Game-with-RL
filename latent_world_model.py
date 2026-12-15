"""Latent world model on the ego-centered encoder, one step per cell move (TD-MPC2 style, JEPA loss).

z = encoder(frame) is a vector. The dynamics predict the next z from z and the move, and are
trained to match the encoding of the real next frame over HORIZON moves (no decoder). SIGReg
keeps the latents from collapsing. Heads on z: which of the four next moves end the game,
food on the move that led here, the return from here, and the expert's next move.
The frame after a cell move shows the whole state, so the model needs no memory.
"""
import argparse
import time

import torch
import torch.nn.functional as F
from torch import nn

from cell_world_model import load
from ego_policy import EgoPolicy
from train_ppo import RUNS
from world_model import sigreg

LATENT, BATCH, HORIZON = 256, 64, 8
PRETRAINED = "clone_rbf_sym_pool4"  # E42
# what a mirror image or a transpose of the frame does to the action ids (none, up, down, left, right)
SYMMETRIES = ((2, [0, 2, 1, 3, 4]), (3, [0, 1, 2, 4, 3]))
TRANSPOSE = [0, 3, 4, 1, 2]


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 512), nn.LayerNorm(512), nn.SiLU(),
                         nn.Linear(512, 512), nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, outputs))


class LatentWorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = EgoPolicy(True, pool=4)
        self.project = nn.Linear(256, LATENT)
        self.dynamics = mlp(LATENT + 4, LATENT)
        self.death, self.policy = mlp(LATENT, 4), mlp(LATENT, 4)
        self.food, self.value = mlp(LATENT, 1), mlp(LATENT, 1)

    def encode(self, frames):
        """Palette-index frames (N, 80, 80) to latents (N, LATENT)."""
        return self.project(self.encoder.features(frames))

    def step(self, z, action):
        """Latent after a move in direction action (1-4)."""
        return self.dynamics(torch.cat([z, F.one_hot(action - 1, 4).float()], 1))

    def loss(self, batch, clean_value=False):
        frames, actions = batch["frame"], batch["action"]
        B, T = actions.shape
        real = self.encode(frames.flatten(0, 1)).view(B, T, LATENT)
        z, imagined = real[:, 0], []
        for t in range(1, T):
            z = self.step(z, actions[:, t])
            imagined.append(z)
        imagined = torch.stack(imagined, 1)

        # the heads see the real latents of all rows and the imagined latents of rows 1 to T-1
        states = torch.cat([real, imagined], 1).flatten(0, 1)

        def rows(key):
            return torch.cat([batch[key], batch[key][:, 1:]], 1).flatten(0, 1)

        alive = ~rows("terminal")
        known_mask = alive & rows("known")
        if clean_value:
            # only train value on noise-free E42 episodes so mixed-noise returns do not conflict
            known_mask = known_mask & (rows("noise") == 0)
        known = known_mask.float()
        after_move = torch.cat([real[:, 1:], imagined], 1).flatten(0, 1)
        ate = torch.cat([batch["food"][:, 1:], batch["food"][:, 1:]], 1).flatten()
        losses = dict(
            pred=F.mse_loss(imagined, real[:, 1:]),
            sigreg=sigreg(real.flatten(0, 1)),
            death=F.binary_cross_entropy_with_logits(self.death(states[alive]), rows("deadly")[alive]),
            policy=F.cross_entropy(self.policy(states[alive]), rows("expert")[alive] - 1),
            value=((self.value(states)[:, 0] - rows("value")) ** 2 * known).sum() / known.sum().clamp(min=1),
            food=F.binary_cross_entropy_with_logits(self.food(after_move)[:, 0], ate))
        weights = dict(sigreg=0.1)  # lambda of LeWorldModel
        total = sum(weights.get(key, 1) * value for key, value in losses.items())
        return total, losses, self.metrics(batch, real, imagined)

    @torch.no_grad()
    def metrics(self, batch, real, imagined):
        """The heads on real latents, and on latents imagined 1 and HORIZON moves ahead."""
        out = {}
        for name, z, t in (("real", real[:, 0], 0), ("ahead1", imagined[:, 0], 1), (f"ahead{HORIZON}", imagined[:, -1], -1)):
            alive = ~batch["terminal"][:, t]
            dead, truth = self.death(z[alive]) > 0, batch["deadly"][:, t][alive] > 0
            out[f"death_recall_{name}"] = (dead & truth).sum() / truth.sum().clamp(min=1)
            out[f"death_precision_{name}"] = (dead & truth).sum() / dead.sum().clamp(min=1)
            out[f"policy_{name}"] = (self.policy(z[alive]).argmax(1) + 1 == batch["expert"][:, t][alive]).float().mean()
            known = alive & batch["known"][:, t]
            out[f"value_error_{name}"] = (self.value(z[known])[:, 0] - batch["value"][:, t][known]).abs().mean()
        ate = batch["food"][:, 1:].flatten() > 0
        out["food_recall_imagined"] = ((self.food(imagined.flatten(0, 1))[:, 0] > 0) & ate).sum() / ate.sum().clamp(min=1)
        # error of the imagined latent against the error of not moving the latent at all
        out["pred_error_ahead1"] = F.mse_loss(imagined[:, 0], real[:, 1])
        out["copy_error_ahead1"] = F.mse_loss(real[:, 0], real[:, 1])
        out[f"pred_error_ahead{HORIZON}"] = F.mse_loss(imagined[:, -1], real[:, -1])
        out[f"copy_error_ahead{HORIZON}"] = F.mse_loss(real[:, 0], real[:, -1])
        return out


def window_starts(data):
    """Rows where a window of HORIZON + 1 rows stays inside one episode."""
    episode = data["first"].long().cumsum(0)
    index = torch.arange(len(episode) - HORIZON)
    return index[episode[index + HORIZON] == episode[index]]


def sample_batch(data, starts, device, symmetry):
    start = starts[torch.randint(len(starts), (BATCH,))]
    index = start[:, None] + torch.arange(HORIZON + 1)
    batch = {key: value[index] for key, value in data.items()}
    if symmetry:  # one random mirror image or rotation of the board for the whole batch
        for dim, relabel in SYMMETRIES + ((None, TRANSPOSE),):
            if torch.rand(()) < 0.5:
                batch["frame"] = batch["frame"].transpose(2, 3) if dim is None else batch["frame"].flip(dim)
                relabel = torch.tensor(relabel)
                batch["action"], batch["expert"] = relabel[batch["action"]], relabel[batch["expert"]]
                batch["deadly"] = batch["deadly"][:, :, relabel[1:] - 1]
    return {key: value.to(device) for key, value in batch.items()}


def train(steps, device, seed, scratch, clean_value=False):
    torch.manual_seed(seed)
    data, val = load("train"), load("val")
    starts, val_starts = window_starts(data), window_starts(val)
    model = LatentWorldModel()
    if not scratch:  # the encoder starts from the cloned policy
        model.encoder.load_state_dict(torch.load(RUNS / PRETRAINED / "policy.pt", map_location="cpu"))
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    run = RUNS / f"latent_world_model{'_scratch' if scratch else ''}{'_cleanval' if clean_value else ''}"
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "w")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    start = time.time()
    for step in range(1, steps + 1):
        total, losses, _ = model.loss(sample_batch(data, starts, device, True), clean_value=clean_value)
        optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 100)
        optimizer.step()
        if step % 200 == 0:
            say(f"{step:6d}  " + "  ".join(f"{key} {value.item():.3f}" for key, value in losses.items())
                + f"  {(time.time() - start) / step:.2f} s/step")
        if step % 1000 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                batches = [model.loss(sample_batch(val, val_starts, device, False), clean_value=clean_value)[2]
                           for _ in range(20)]
            model.train()
            say("   val  " + "  ".join(f"{key} {sum(b[key].item() for b in batches) / len(batches):.3f}"
                                      for key in batches[0]))
            torch.save(model.state_dict(), run / "model.pt")
    log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scratch", action="store_true", help="random encoder instead of the cloned policy's")
    parser.add_argument("--clean-value", action="store_true", help="train value head only on noise=0 episodes")
    args = parser.parse_args()
    train(args.steps, args.device, args.seed, args.scratch, args.clean_value)
