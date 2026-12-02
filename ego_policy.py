"""Egocentric policy: the frame is re-centered on the head before the network sees it."""
import torch
from torch import nn

from rbf import RBF
from visual_env import PALETTE

LOCAL = 15  # local view: 31x31 cells around the head
FAR = 80    # far view: 160x160 cells, so the whole board is always inside


def ego_views(frames):
    """Palette-index frames (N, 80, 80) to the two views centered on the head.

    The head is the only white cell. Cells outside the board count as wall.
    """
    rows = torch.arange(len(frames), device=frames.device)[:, None, None]
    flat = (frames == 4).flatten(1).float().argmax(1)
    hy, hx = flat // 80, flat % 80
    views = []
    for low, high in ((-LOCAL, LOCAL + 1), (-FAR, FAR)):
        offsets = torch.arange(low, high, device=frames.device)
        ys, xs = hy[:, None] + offsets, hx[:, None] + offsets
        inside = ((ys >= 0) & (ys < 80))[:, :, None] & ((xs >= 0) & (xs < 80))[:, None, :]
        view = frames[rows, ys.clamp(0, 79)[:, :, None], xs.clamp(0, 79)[:, None, :]]
        views.append(torch.where(inside, view, torch.ones_like(view)))
    return views


class EgoPolicy(nn.Module):
    """Actor and critic on single frames. use_rbf=False feeds normalized RGB instead of RBF features."""

    def __init__(self, use_rbf=True):
        super().__init__()
        self.register_buffer("palette", torch.tensor(PALETTE, dtype=torch.float32) / 255)
        self.rbf = RBF() if use_rbf else None
        channels = self.rbf.out_channels if use_rbf else 3
        self.local = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),  # 16x16
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),  # 8x8
            nn.Flatten())
        self.far = nn.Sequential(
            nn.Conv2d(channels, 32, 3, stride=2, padding=1), nn.ReLU(),  # 80x80
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),        # 40x40
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),        # 20x20
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),        # 10x10
            nn.Flatten())
        self.trunk = nn.Sequential(nn.Linear(64 * 8 * 8 + 64 * 10 * 10, 256), nn.ReLU())
        self.actor = nn.Linear(256, 5)
        self.critic = nn.Linear(256, 1)

    def features(self, frames):
        # A frame has five colors, so the RBF features of its pixels are a lookup in a 5-row table
        colors = self.palette if self.rbf is None else self.rbf(self.palette)
        local, far = ego_views(frames)
        local = colors[local.long()].permute(0, 3, 1, 2)
        far = colors[far.long()].permute(0, 3, 1, 2)
        return self.trunk(torch.cat([self.local(local), self.far(far)], 1))

    def forward(self, frames):
        x = self.features(frames)
        return self.actor(x), self.critic(x).squeeze(1)
