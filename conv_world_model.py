"""World model with a spatial latent: a ConvGRU predicts with the action and corrects with the frame.

The latent is a 10x10 feature map, so walls, head and food keep their place. Training filters
a context of frames and then predicts the rest of the window from the actions alone.
Objectives: "recon" decodes the predicted frames, "jepa" predicts the frame embedding (LeJEPA).
"""
import argparse
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from rbf import RBF
from train_ppo import RUNS
from visual_env import PALETTE
from world_model import load, sigreg

CHANNELS = 64
BATCH, CONTEXT, HORIZON = 16, 24, 24  # window = context frames, then open-loop steps
# loss weight per pixel color: background, wall, food, body, head. 99% of a frame is background
PIXEL_WEIGHTS = (1.0, 10.0, 100.0, 10.0, 100.0)


class ConvGRU(nn.Module):
    """GRU cell on feature maps."""

    def __init__(self, inputs, hidden):
        super().__init__()
        self.gates = nn.Conv2d(inputs + hidden, 2 * hidden, 3, padding=1)
        self.candidate = nn.Conv2d(inputs + hidden, hidden, 3, padding=1)

    def forward(self, x, h):
        reset, update = self.gates(torch.cat([x, h], 1)).sigmoid().chunk(2, 1)
        new = self.candidate(torch.cat([x, reset * h], 1)).tanh()
        return (1 - update) * h + update * new


class ConvWorldModel(nn.Module):
    def __init__(self, objective="recon"):
        super().__init__()
        self.objective = objective
        self.register_buffer("palette", torch.tensor(PALETTE, dtype=torch.float32))
        self.register_buffer("pixel_weights", torch.tensor(PIXEL_WEIGHTS))
        self.rbf = RBF()
        self.encoder = nn.Sequential(
            nn.Conv2d(self.rbf.out_channels, 32, 3, stride=2, padding=1), nn.SiLU(),  # 40x40
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),                     # 20x20
            nn.Conv2d(64, CHANNELS, 3, stride=2, padding=1))                          # 10x10
        self.predict = ConvGRU(5, CHANNELS)         # input: the action as 5 constant planes
        self.correct = ConvGRU(CHANNELS, CHANNELS)  # input: the embedding of the new frame
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(CHANNELS, 64, 4, stride=2, padding=1), nn.SiLU(),  # 20x20
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.SiLU(),        # 40x40
            nn.ConvTranspose2d(32, 5, 4, stride=2, padding=1))                    # 80x80, one logit per color
        # 3 reward classes (-1, 0, +1), continue, head x, y, speed, accel, 4 directions, 4 collision kinds
        self.heads = nn.Sequential(
            nn.Conv2d(CHANNELS, 32, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(),
            nn.Linear(32 * 25, 256), nn.SiLU(), nn.Linear(256, 16))
        # jepa: one code per frame, predicted from the state before the frame is seen
        self.project = nn.Sequential(nn.Flatten(), nn.Linear(CHANNELS * 100, 256))
        self.predictor = nn.Sequential(nn.Flatten(), nn.Linear(CHANNELS * 100, 256), nn.SiLU(), nn.Linear(256, 256))

    def embed(self, frames):
        """Palette-index frames (N, 80, 80) to feature maps (N, C, 10, 10)."""
        rgb = self.palette[frames.long()] / 255
        return self.encoder(self.rbf(rgb).permute(0, 3, 1, 2))

    def step(self, h, action, embed=None):
        """Predicts the next state from the action. With an embedding it also corrects it.

        Returns the state before and after the frame is seen.
        """
        planes = F.one_hot(action, 5).float()[:, :, None, None].expand(-1, -1, 10, 10)
        prior = self.predict(planes, h)
        return prior, prior if embed is None else self.correct(embed, prior)

    def loss(self, batch, collision_weights, reward_weights):
        frames, actions = batch["frame"], batch["action"]
        B, T = actions.shape
        embed = self.embed(frames.flatten(0, 1)).view(B, T, CHANNELS, 10, 10)
        h = torch.zeros(B, CHANNELS, 10, 10, device=embed.device)
        priors, states = [], []
        for t in range(T):
            prior, h = self.step(h, actions[:, t], embed[:, t] if t < CONTEXT else None)
            priors.append(prior)
            states.append(h)
        # the first step has no history, so it is left out of every loss
        priors = torch.stack(priors[1:], 1).flatten(0, 1)
        states = torch.stack(states[1:], 1).flatten(0, 1)
        target = frames[:, 1:].flatten(0, 1).long()
        reward, labels = batch["reward"][:, 1:].flatten(), batch["labels"][:, 1:].flatten(0, 1)
        alive = (~batch["terminal"][:, 1:]).flatten().float()

        # with jepa the decoder only draws pictures and sends no gradient into the model
        logits = self.decoder(priors if self.objective == "recon" else priors.detach())
        heads = self.heads(states)
        collision = F.cross_entropy(heads[:, 12:], batch["collision"][:, 1:].flatten(),
                                    weight=collision_weights, reduction="none")
        losses = dict(
            recon=F.cross_entropy(logits, target, weight=self.pixel_weights, reduction="none").sum((1, 2)).mean(),
            reward=F.cross_entropy(heads[:, :3], reward, weight=reward_weights),
            cont=F.binary_cross_entropy_with_logits(heads[:, 3], alive),
            labels=F.mse_loss(heads[:, 4:8], labels),
            direction=F.cross_entropy(heads[:, 8:12], batch["direction"][:, 1:].flatten()),
            collision=(collision * alive).sum() / alive.sum())  # no risk label after the episode ended
        if self.objective == "jepa":
            # LeJEPA loss with lambda = 0.05: SIGReg keeps the frame codes from collapsing
            code = self.project(embed[:, 1:].flatten(0, 1))
            losses.update(pred=F.mse_loss(self.predictor(priors), code), sigreg=sigreg(code))
        weights = dict(pred=0.95, sigreg=0.05)
        total = sum(weights.get(key, 1) * value for key, value in losses.items())

        # share of frames with the right head and food pixel, one step ahead and in the open-loop part
        pred = logits.argmax(1)
        open_loop = (torch.arange(1, T, device=pred.device) >= CONTEXT).repeat(B)[:, None, None]

        def pixel_acc(color, part):
            return ((pred == color) & (target == color) & part).sum() / ((target == color) & part).sum().clamp(min=1)

        nonzero = reward != 1
        metrics = dict(losses, total=total,
                       head_1step=pixel_acc(4, ~open_loop), food_1step=pixel_acc(2, ~open_loop),
                       head_open=pixel_acc(4, open_loop), food_open=pixel_acc(2, open_loop),
                       reward_recall=((heads[:, :3].argmax(1) == reward) & nonzero).sum() / nonzero.sum().clamp(min=1))
        return total, metrics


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
    counts = torch.bincount(data["collision"][~data["terminal"]], minlength=4).float()
    weights = (counts.sum() / (4 * counts)).clamp(max=100).to(device)  # rare collision kinds weigh more
    counts = torch.bincount(data["reward"], minlength=3).float()
    reward_weights = (counts.sum() / (3 * counts)).clamp(max=100).to(device)  # so do nonzero rewards
    model = ConvWorldModel(objective).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    run = RUNS / f"conv_world_model_{objective}"
    run.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(RUNS / "tb" / run.name))
    start = time.time()
    for step in range(1, steps + 1):
        total, metrics = model.loss(sample_batch(data, starts, device), weights, reward_weights)
        optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 100)
        optimizer.step()
        if step % 100 == 0:
            for key, value in metrics.items():
                writer.add_scalar(f"train/{key}", value.item(), step)
            print(f"{step:6d}  recon {metrics['recon'].item():8.2f}  "
                  f"head {metrics['head_1step'].item():.2f} / {metrics['head_open'].item():.2f}  "
                  f"food {metrics['food_1step'].item():.2f} / {metrics['food_open'].item():.2f}  "
                  f"reward {metrics['reward_recall'].item():.2f}  {(time.time() - start) / step:.2f} s/step", flush=True)
        if step % 1000 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                batches = [model.loss(sample_batch(val, val_starts, device), weights, reward_weights)[1] for _ in range(10)]
            model.train()
            mean = {key: sum(b[key].item() for b in batches) / len(batches) for key in batches[0]}
            for key, value in mean.items():
                writer.add_scalar(f"val/{key}", value, step)
            print("   val ", "  ".join(f"{key} {value:.3f}" for key, value in mean.items()), flush=True)
            torch.save(model.state_dict(), run / "model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=["recon", "jepa"], default="recon")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.objective, args.steps, args.device, args.seed)
