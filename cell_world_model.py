"""World model at one step per cell move: ConvGRU dynamics with TD-MPC2-style heads.

A step is one move of the head into a new cell, and the action is the direction of that move.
The latent is a 20x20 feature map (4x4 board cells each). Objectives: "jepa" predicts the
embedding of the next frame (LeJEPA, SIGReg against collapse), "recon" decodes the frame.
Heads: food on the last move, death for each of the four next moves, the return from here
(Monte Carlo, policy that collected the data) and the expert's next move as a planning prior.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from collect_data import DATA
from conv_world_model import ConvGRU
from rbf import RBF
from train_ppo import RUNS
from visual_env import PALETTE
from world_model import sigreg

CHANNELS, SIZE = 64, 20
BATCH, CONTEXT, HORIZON = 32, 8, 8  # window: context moves with frames, then open-loop moves
GAMMA = 0.98                        # per cell move
CUT = 100                           # rows before a time-limit end whose return is unknown
# loss weight per pixel color: background, wall, food, body, head
PIXEL_WEIGHTS = (1.0, 10.0, 100.0, 10.0, 100.0)


def load(split):
    d = np.load(DATA / f"cells_{split}.npz")
    first, terminal, reward = d["first"], d["terminal"], d["reward"].astype(np.float32)
    value, known = np.zeros(len(reward), np.float32), np.ones(len(reward), bool)
    ret, cut = 0.0, 0
    for t in range(len(reward) - 1, -1, -1):
        if t == len(reward) - 1 or first[t + 1]:  # last row of an episode
            ret, cut = 0.0, 0 if terminal[t] else CUT
        else:
            ret = reward[t + 1] + GAMMA * ret
        value[t], known[t] = ret, cut <= 0
        cut -= 1
    return dict(frame=torch.tensor(d["frame"]), action=torch.tensor(d["action"]),
                food=torch.tensor(d["reward"] > 0).float(), first=torch.tensor(first),
                terminal=torch.tensor(terminal), value=torch.tensor(value), known=torch.tensor(known),
                expert=torch.tensor(d["expert"]), deadly=torch.tensor(d["deadly"]).float(),
                noise=torch.tensor(d["noise"], dtype=torch.float32))


def head(outputs):
    """Small network from the latent map to a vector."""
    return nn.Sequential(
        nn.Conv2d(CHANNELS, 32, 3, stride=2, padding=1), nn.SiLU(),  # 10x10
        nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.SiLU(),        # 5x5
        nn.Flatten(), nn.Linear(32 * 25, 256), nn.SiLU(), nn.Linear(256, outputs))


class CellWorldModel(nn.Module):
    def __init__(self, objective="jepa"):
        super().__init__()
        self.objective = objective
        self.register_buffer("palette", torch.tensor(PALETTE, dtype=torch.float32))
        self.register_buffer("pixel_weights", torch.tensor(PIXEL_WEIGHTS))
        self.rbf = RBF()
        self.encoder = nn.Sequential(
            nn.Conv2d(self.rbf.out_channels, 32, 3, stride=2, padding=1), nn.SiLU(),  # 40x40
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),                     # 20x20
            nn.Conv2d(64, CHANNELS, 3, padding=1))
        self.predict = ConvGRU(4, CHANNELS)         # input: the direction as 4 constant planes
        self.correct = ConvGRU(CHANNELS, CHANNELS)  # input: the embedding of the new frame
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(CHANNELS, 64, 4, stride=2, padding=1), nn.SiLU(),  # 40x40
            nn.ConvTranspose2d(64, 5, 4, stride=2, padding=1))                    # 80x80, one logit per color
        self.food, self.death, self.value, self.policy = head(1), head(1), head(1), head(4)
        self.project = nn.Sequential(nn.Flatten(), nn.Linear(CHANNELS * SIZE * SIZE, 256))
        self.predictor = nn.Sequential(nn.Flatten(), nn.Linear(CHANNELS * SIZE * SIZE, 256), nn.SiLU(),
                                       nn.Linear(256, 256))

    def embed(self, frames):
        """Palette-index frames (N, 80, 80) to feature maps (N, C, 20, 20)."""
        rgb = self.palette[frames.long()] / 255
        return self.encoder(self.rbf(rgb).permute(0, 3, 1, 2))

    def step(self, h, action):
        """State after moving in direction action (1-4), before the new frame is seen."""
        planes = F.one_hot(action - 1, 4).float()[:, :, None, None].expand(-1, -1, SIZE, SIZE)
        return self.predict(planes, h)

    def death_logits(self, h):
        """Death logit for each of the four next moves, (N, 4)."""
        n = len(h)
        moves = torch.arange(1, 5, device=h.device).repeat_interleave(n)
        return self.death(self.step(h.repeat(4, 1, 1, 1), moves)).view(4, n).T

    def loss(self, batch):
        frames, actions = batch["frame"], batch["action"]
        B, T = actions.shape
        embed = self.embed(frames.flatten(0, 1)).view(B, T, CHANNELS, SIZE, SIZE)
        h = self.correct(embed[:, 0], torch.zeros_like(embed[:, 0]))
        priors, states = [], [h]
        for t in range(1, T):
            prior = self.step(h, actions[:, t])
            h = self.correct(embed[:, t], prior) if t < CONTEXT else prior
            priors.append(prior)
            states.append(h)
        priors, states = torch.stack(priors, 1).flatten(0, 1), torch.stack(states, 1).flatten(0, 1)

        def rows(key, start):
            return batch[key][:, start:].flatten(0, 1)

        alive = ~rows("terminal", 0)  # states with a frame inside the episode
        known = alive & rows("known", 0)
        losses = dict(
            food=F.binary_cross_entropy_with_logits(self.food(priors)[:, 0], rows("food", 1)),
            # no class weights: the planner needs calibrated death probabilities (6% of moves are deadly)
            death=F.binary_cross_entropy_with_logits(self.death_logits(states[alive]), rows("deadly", 0)[alive]),
            value=((self.value(states)[:, 0] - rows("value", 0)) ** 2 * known).sum() / known.sum().clamp(min=1),
            policy=F.cross_entropy(self.policy(states[alive]), rows("expert", 0)[alive] - 1))
        # with jepa the decoder only draws pictures and sends no gradient into the model
        logits = self.decoder(priors if self.objective == "recon" else priors.detach())
        target = frames[:, 1:].flatten(0, 1).long()
        losses["recon"] = F.cross_entropy(logits, target, weight=self.pixel_weights, reduction="none").sum((1, 2)).mean()
        if self.objective == "jepa":
            code = self.project(embed[:, 1:].flatten(0, 1))
            losses.update(pred=F.mse_loss(self.predictor(priors), code), sigreg=sigreg(code))
        weights = dict(pred=0.95, sigreg=0.05)
        total = sum(weights.get(key, 1) * value for key, value in losses.items())
        return total, losses, self.metrics(batch, priors, states, logits, target)

    @torch.no_grad()
    def metrics(self, batch, priors, states, logits, target):
        """Separate numbers for the context moves and for the open-loop moves."""
        B, T = batch["action"].shape
        step = torch.arange(T, device=states.device).repeat(B)
        alive = ~batch["terminal"].flatten()
        out = {}
        for part, mask in (("context", step < CONTEXT), ("open", step >= CONTEXT)):
            m = mask & alive
            dead = self.death_logits(states[m]) > 0
            truth = batch["deadly"].flatten(0, 1)[m] > 0
            out[f"death_recall_{part}"] = (dead & truth).sum() / truth.sum().clamp(min=1)
            out[f"death_precision_{part}"] = (dead & truth).sum() / dead.sum().clamp(min=1)
            out[f"policy_{part}"] = (self.policy(states[m]).argmax(1) + 1 == batch["expert"].flatten()[m]).float().mean()
            k = m & batch["known"].flatten()
            out[f"value_error_{part}"] = (self.value(states[k])[:, 0] - batch["value"].flatten()[k]).abs().mean()
            # the moves into frames 1..T-1, step t of the priors is move t + 1
            p = mask.view(B, T)[:, 1:].flatten()
            food = batch["food"][:, 1:].flatten()[p] > 0
            out[f"food_recall_{part}"] = ((self.food(priors[p])[:, 0] > 0) & food).sum() / food.sum().clamp(min=1)
            pred = logits.argmax(1)[p]
            head = target[p] == 4
            out[f"head_pixel_{part}"] = ((pred == 4) & head).sum() / head.sum().clamp(min=1)
        return out


def window_starts(data):
    """Rows where a window of CONTEXT + HORIZON rows stays inside one episode."""
    episode = data["first"].long().cumsum(0)
    index = torch.arange(len(episode) - CONTEXT - HORIZON + 1)
    return index[episode[index + CONTEXT + HORIZON - 1] == episode[index]]


def sample_batch(data, starts, device):
    start = starts[torch.randint(len(starts), (BATCH,))]
    index = start[:, None] + torch.arange(CONTEXT + HORIZON)
    return {key: value[index].to(device) for key, value in data.items()}


def train(objective, steps, device, seed):
    torch.manual_seed(seed)
    data, val = load("train"), load("val")
    starts, val_starts = window_starts(data), window_starts(val)
    model = CellWorldModel(objective).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    run = RUNS / f"cell_world_model_{objective}"
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "w")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    say(f"{len(starts)} training windows, {int(data['deadly'].sum())} deadly moves in "
        f"{int((~data['terminal']).sum() * 4)}, {int(data['food'].sum())} food")
    start = time.time()
    for step in range(1, steps + 1):
        total, losses, _ = model.loss(sample_batch(data, starts, device))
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
                batches = [model.loss(sample_batch(val, val_starts, device))[2] for _ in range(20)]
            model.train()
            say("   val  " + "  ".join(f"{key} {sum(b[key].item() for b in batches) / len(batches):.3f}"
                                      for key in batches[0]))
            torch.save(model.state_dict(), run / "model.pt")
    log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=["jepa", "recon"], default="jepa")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.objective, args.steps, args.device, args.seed)
