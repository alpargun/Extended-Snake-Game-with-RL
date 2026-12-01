"""Dreamer-style world model: an RSSM with categorical latents, trained on recorded episodes.

Two objectives for the same model: "recon" redraws the frame from the latent (Dreamer),
"jepa" predicts the embedding of the next frame, regularized with SIGReg (LeJEPA).
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from collect_data import DATA
from rbf import RBF
from train_ppo import RUNS, Encoder
from visual_env import PALETTE

DETER, GROUPS, CLASSES, HIDDEN = 256, 16, 16, 256
STOCH = GROUPS * CLASSES
FEAT = DETER + STOCH
BATCH, LENGTH = 16, 64


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.LayerNorm(HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, outputs))


def sigreg(x, slices=1024):
    """SIGReg of LeJEPA (Balestriero and LeCun, 2025) for embeddings x of shape (N, D).

    Epps-Pulley test of random 1D projections against N(0, 1), written with cos and sin
    instead of complex numbers.
    """
    directions = torch.randn(x.shape[1], slices, device=x.device)
    directions = directions / directions.norm(dim=0)
    t = torch.linspace(-5, 5, 17, device=x.device)
    window = torch.exp(-0.5 * t ** 2)  # characteristic function of N(0, 1), also the weight
    xt = (x @ directions).unsqueeze(2) * t  # (N, slices, 17)
    error = ((xt.cos().mean(0) - window) ** 2 + xt.sin().mean(0) ** 2) * window
    integral = ((error[:, 1:] + error[:, :-1]) / 2).sum(1) * (t[1] - t[0])  # trapezoid rule
    return (integral * len(x)).mean()


class WorldModel(nn.Module):
    def __init__(self, objective="recon"):
        super().__init__()
        self.objective = objective
        self.register_buffer("palette", torch.tensor(PALETTE, dtype=torch.float32))
        self.encoder = Encoder(1, RBF())
        self.inputs = nn.Sequential(nn.Linear(STOCH + 5, HIDDEN), nn.LayerNorm(HIDDEN), nn.SiLU())
        self.gru = nn.GRUCell(HIDDEN, DETER)
        self.prior = mlp(DETER, STOCH)
        self.posterior = mlp(DETER + 256, STOCH)
        self.decoder = nn.Sequential(
            nn.Linear(FEAT, 64 * 5 * 5), nn.SiLU(), nn.Unflatten(1, (64, 5, 5)),
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1), nn.SiLU(),  # 10x10
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1), nn.SiLU(),  # 20x20
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.SiLU(),  # 40x40
            nn.ConvTranspose2d(32, 5, 4, stride=2, padding=1))              # 80x80, one logit per color
        self.reward = mlp(FEAT, 3)    # classes for -1, 0, +1
        self.cont = mlp(FEAT, 1)
        self.percept = mlp(FEAT, 12)  # head x, y, speed, accel, 4 directions, 4 collision kinds
        # jepa: the projected embedding of a frame is predicted from the state before seeing it
        self.project = nn.Linear(256, 256)
        self.predictor = mlp(FEAT, 256)

    def probs(self, logits):
        """Categorical probabilities per latent group, mixed with 1% uniform."""
        return 0.99 * logits.view(-1, GROUPS, CLASSES).softmax(-1) + 0.01 / CLASSES

    def sample(self, probs):
        """One-hot sample with straight-through gradients."""
        index = torch.multinomial(probs.reshape(-1, CLASSES), 1).view(-1, GROUPS)
        onehot = F.one_hot(index, CLASSES).float()
        return (onehot + probs - probs.detach()).flatten(1)

    def step(self, h, z, action):
        """Advances the deterministic state and returns the prior over the next latent."""
        h = self.gru(self.inputs(torch.cat([z, F.one_hot(action, 5).float()], -1)), h)
        return h, self.probs(self.prior(h))

    def observe(self, frames, actions, first):
        """Filters sequences of shape (B, T).

        Returns the features after and before seeing each frame, the frame embeddings,
        and the posterior and prior probabilities.
        """
        B, T = actions.shape
        rgb = self.palette[frames.long()].permute(0, 1, 4, 2, 3)  # (B, T, 3, 80, 80), values 0-255
        embed = self.encoder(rgb.flatten(0, 1)).view(B, T, -1)
        h = torch.zeros(B, DETER, device=embed.device)
        z = torch.zeros(B, STOCH, device=embed.device)
        feats, guesses, posts, priors = [], [], [], []
        for t in range(T):
            keep = (~first[:, t]).float().unsqueeze(1)  # zero state at episode starts
            h, prior = self.step(h * keep, z * keep, actions[:, t])
            guesses.append(torch.cat([h, self.sample(prior)], -1))
            post = self.probs(self.posterior(torch.cat([h, embed[:, t]], -1)))
            z = self.sample(post)
            feats.append(torch.cat([h, z], -1))
            posts.append(post)
            priors.append(prior)
        return torch.stack(feats, 1), torch.stack(guesses, 1), embed, torch.stack(posts, 1), torch.stack(priors, 1)

    def loss(self, batch, collision_weights):
        feats, guesses, embed, post, prior = self.observe(batch["frame"], batch["action"], batch["first"])
        feats, guesses, embed = feats.flatten(0, 1), guesses.flatten(0, 1), embed.flatten(0, 1)
        target = batch["frame"].flatten(0, 1).long()
        alive = (~batch["terminal"]).flatten().float()

        def kl(p, q):  # (B, T), with 1 nat of free bits
            return (p * (p.log() - q.log())).sum((-2, -1)).clamp(min=1).mean()

        # with jepa the decoder only draws pictures and sends no gradient into the model
        logits = self.decoder(feats if self.objective == "recon" else feats.detach())
        reward_logits = self.reward(feats)
        percept = self.percept(feats)
        collision = F.cross_entropy(percept[:, 8:], batch["collision"].flatten(),
                                    weight=collision_weights, reduction="none")
        losses = dict(
            recon=F.cross_entropy(logits, target, reduction="none").sum((1, 2)).mean(),
            reward=F.cross_entropy(reward_logits, batch["reward"].flatten()),
            cont=F.binary_cross_entropy_with_logits(self.cont(feats).squeeze(1), alive),
            labels=F.mse_loss(percept[:, :4], batch["labels"].flatten(0, 1)),
            direction=F.cross_entropy(percept[:, 4:8], batch["direction"].flatten()),
            collision=(collision * alive).sum() / alive.sum(),  # no risk label after the episode ended
            dyn=kl(post.detach(), prior), rep=kl(post, prior.detach()))
        if self.objective == "jepa":
            # LeJEPA loss with lambda = 0.05: SIGReg keeps the projected embedding from collapsing
            code = self.project(embed)
            losses.update(pred=F.mse_loss(self.predictor(guesses), code), sigreg=sigreg(code))
        weights = dict(dyn=0.5, rep=0.1, pred=0.95, sigreg=0.05)
        total = sum(weights.get(key, 1) * value for key, value in losses.items())

        # share of frames whose head and food pixels are reconstructed, and recall of nonzero rewards
        pred = logits.argmax(1)
        nonzero = batch["reward"].flatten() != 1
        metrics = dict(losses, total=total,
                       head_acc=((pred == 4) & (target == 4)).sum() / (target == 4).sum(),
                       food_acc=((pred == 2) & (target == 2)).sum() / (target == 2).sum().clamp(min=1),
                       reward_recall=((reward_logits.argmax(1) == batch["reward"].flatten()) & nonzero).sum()
                       / nonzero.sum().clamp(min=1))
        return total, metrics


def load(split):
    d = np.load(DATA / f"{split}.npz")
    labels = np.stack([d["head"][:, 0] / 79, d["head"][:, 1] / 79, np.log2(d["speed"] / 4) / 7, d["accel"] / 80], 1)
    return dict(frame=torch.tensor(d["frame"]), action=torch.tensor(d["action"]),
                reward=torch.tensor(d["reward"]).long() + 1, first=torch.tensor(d["first"]),
                terminal=torch.tensor(d["terminal"]), labels=torch.tensor(labels, dtype=torch.float32),
                direction=torch.tensor(d["direction"]), collision=torch.tensor(d["collision"]))


def sample_batch(data, device):
    """Random windows of LENGTH rows. A window may cross episodes, the first flag resets the state."""
    start = torch.randint(len(data["action"]) - LENGTH, (BATCH,))
    index = start[:, None] + torch.arange(LENGTH)
    return {key: value[index].to(device) for key, value in data.items()}


def train(objective, steps, device, seed):
    torch.manual_seed(seed)
    data, val = load("train"), load("val")
    counts = torch.bincount(data["collision"][~data["terminal"]], minlength=4).float()
    weights = (counts.sum() / (4 * counts)).clamp(max=100).to(device)  # rare collision kinds weigh more
    model = WorldModel(objective).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    run = RUNS / f"world_model_{objective}"
    run.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(RUNS / "tb" / run.name))
    start = time.time()
    for step in range(1, steps + 1):
        total, metrics = model.loss(sample_batch(data, device), weights)
        optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 100)
        optimizer.step()
        if step % 100 == 0:
            for key, value in metrics.items():
                writer.add_scalar(f"train/{key}", value.item(), step)
            print(f"{step:6d}  recon {metrics['recon'].item():8.2f}  dyn {metrics['dyn'].item():5.2f}  "
                  f"head {metrics['head_acc'].item():.2f}  food {metrics['food_acc'].item():.2f}  "
                  f"reward {metrics['reward_recall'].item():.2f}  {(time.time() - start) / step:.2f} s/step", flush=True)
        if step % 1000 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                batches = [model.loss(sample_batch(val, device), weights)[1] for _ in range(10)]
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
