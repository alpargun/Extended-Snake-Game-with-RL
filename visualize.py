"""Real frames next to frames imagined by the world model from actions alone."""
import argparse

import matplotlib.pyplot as plt
import torch

from conv_world_model import CONTEXT, HORIZON, CHANNELS, ConvWorldModel, window_starts
from train_ppo import RUNS
from visual_env import PALETTE
from world_model import load

ROWS = 4                   # validation windows shown
STEPS = (0, 4, 8, 12, 16, 20, 24)  # open-loop steps after the last seen frame


def imagine(model, frames, actions):
    """Filters CONTEXT frames, then predicts HORIZON frames from the actions. Returns (B, T, 80, 80)."""
    B, T = actions.shape
    embed = model.embed(frames.flatten(0, 1)).view(B, T, CHANNELS, 10, 10)
    h = torch.zeros(B, CHANNELS, 10, 10)
    predicted = []
    for t in range(T):
        prior, h = model.step(h, actions[:, t], embed[:, t] if t < CONTEXT else None)
        predicted.append(model.decoder(prior).argmax(1))
    return torch.stack(predicted, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=["recon", "jepa"], default="recon")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run = RUNS / f"conv_world_model_{args.objective}"
    model = ConvWorldModel(args.objective)
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    model.eval()

    data = load("val")
    starts = window_starts(data)
    torch.manual_seed(args.seed)
    index = starts[torch.randint(len(starts), (ROWS,))][:, None] + torch.arange(CONTEXT + HORIZON)
    frames, actions = data["frame"][index], data["action"][index]
    with torch.no_grad():
        predicted = imagine(model, frames, actions)

    fig, axes = plt.subplots(2 * ROWS, len(STEPS), figsize=(2.6 * len(STEPS), 5.2 * ROWS))
    for row in range(ROWS):
        for col, step in enumerate(STEPS):
            t = CONTEXT - 1 + step
            for offset, (name, images) in enumerate((("real", frames), ("imagined", predicted))):
                ax = axes[2 * row + offset, col]
                ax.imshow(PALETTE[images[row, t].numpy()], interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{name}, +{step} steps", fontsize=9)
    fig.tight_layout()
    fig.savefig(run / "rollout.png", dpi=150)
    print("saved", run / "rollout.png")
