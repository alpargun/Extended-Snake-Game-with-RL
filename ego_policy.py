"""Egocentric policy: the frame is re-centered on the head before the network sees it."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from rbf import RBF
from visual_env import PALETTE

LOCAL = 15  # local view: 31x31 cells around the head at full detail
FAR = 80    # far view: 160x160 cells, so the whole board is always inside
POOL = 8    # the far view is max-pooled to 20x20 by default


def ego_views(frames):
    """Palette-index frames (N, 80, 80) or stacked (N, K, 80, 80) to the two views centered on the head.

    When stacked, all K frames are centered on the head position of the newest frame (frames[:, -1]),
    so motion, speed, and tail movement appear directly in the local and far views.
    Cells outside the board count as wall (index 1).
    """
    stacked = frames.ndim == 4
    latest = frames[:, -1] if stacked else frames
    rows = torch.arange(len(latest), device=frames.device)[:, None, None]
    flat = (latest == 4).flatten(1).float().argmax(1)
    hy, hx = flat // 80, flat % 80
    views = []
    for low, high in ((-LOCAL, LOCAL + 1), (-FAR, FAR)):
        offsets = torch.arange(low, high, device=frames.device)
        ys, xs = hy[:, None] + offsets, hx[:, None] + offsets
        inside = ((ys >= 0) & (ys < 80))[:, :, None] & ((xs >= 0) & (xs < 80))[:, None, :]
        cy, cx = ys.clamp(0, 79)[:, :, None], xs.clamp(0, 79)[:, None, :]
        if stacked:
            view = frames[rows[:, None], torch.arange(frames.shape[1], device=frames.device)[None, :, None, None],
                          cy[:, None], cx[:, None]]
            views.append(torch.where(inside[:, None], view, torch.ones_like(view)))
        else:
            view = frames[rows, cy, cx]
            views.append(torch.where(inside, view, torch.ones_like(view)))
    return views


class ResBlock(nn.Module):
    """Residual conv block with GroupNorm (batch-size independent for RL and eval)."""

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x):
        return F.relu(x + self.block(x))


class EgoPolicy(nn.Module):
    """Actor and critic on single or stacked frames. use_rbf=False feeds normalized RGB instead of RBF features."""

    def __init__(self, use_rbf=True, pool=POOL, n_stack=1, pre_pool=False, arch="cnn"):
        super().__init__()
        self.pool = pool
        self.n_stack = n_stack
        self.pre_pool = pre_pool
        self.arch = arch
        self.register_buffer("palette", torch.tensor(PALETTE, dtype=torch.float32) / 255)
        self.rbf = RBF() if use_rbf else None
        base_channels = self.rbf.out_channels if use_rbf else 3
        local_channels = base_channels * n_stack
        far_base = 16 if pre_pool else base_channels
        if pre_pool:
            # Learned non-negative color projection before max-pooling so single-pixel food is not masked
            self.far_proj = nn.Linear(base_channels, far_base)
        far_channels = far_base * n_stack

        if arch == "resnet":
            self.features_dim = 512
            self.local = nn.Sequential(
                nn.Conv2d(local_channels, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
                ResBlock(64),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),  # 16x16
                ResBlock(64),
                nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.ReLU(),  # 8x8
                ResBlock(96),
                nn.Conv2d(96, 32, 1), nn.ReLU(),
                nn.Flatten())
            far = [nn.Conv2d(far_channels, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.ReLU(), ResBlock(48)]
            width = 48
            n_down = int(math.log2(2 * FAR // pool // 10))  # strided convolutions down to 10x10
            for i in range(n_down):
                nxt = 96 if i == n_down - 1 else 64
                far += [nn.Conv2d(width, nxt, 3, stride=2, padding=1), nn.GroupNorm(8, nxt), nn.ReLU(), ResBlock(nxt)]
                width = nxt
            far += [nn.Conv2d(width, 32, 1), nn.ReLU()]
            self.far = nn.Sequential(*far, nn.Flatten())
            self.trunk = nn.Sequential(
                nn.Linear(32 * 8 * 8 + 32 * 10 * 10, self.features_dim),
                nn.LayerNorm(self.features_dim),
                nn.ReLU())
        else:
            self.features_dim = 256
            self.local = nn.Sequential(
                nn.Conv2d(local_channels, 32, 3, padding=1), nn.ReLU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),  # 16x16
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),  # 8x8
                nn.Flatten())
            far, width = [nn.Conv2d(far_channels, 32, 3, padding=1), nn.ReLU()], 32
            for _ in range(int(math.log2(2 * FAR // pool // 10))):  # strided convolutions down to 10x10
                far += [nn.Conv2d(width, 64, 3, stride=2, padding=1), nn.ReLU()]
                width = 64
            self.far = nn.Sequential(*far, nn.Flatten())
            self.trunk = nn.Sequential(nn.Linear(64 * 8 * 8 + 64 * 10 * 10, self.features_dim), nn.ReLU())

        self.actor = nn.Linear(self.features_dim, 5)
        self.critic = nn.Linear(self.features_dim, 1)

    def features(self, frames):
        # A frame has five colors, so the RBF features of its pixels are a lookup in a 5-row table
        colors = self.palette if self.rbf is None else self.rbf(self.palette)
        far_colors = F.relu(self.far_proj(colors)) if self.pre_pool else colors
        local, far = ego_views(frames)
        if frames.ndim == 4:
            # (N, K, H, W, C) -> (N, K*C, H, W)
            b, k = frames.shape[:2]
            local = colors[local.long()].permute(0, 1, 4, 2, 3).reshape(b, k * colors.shape[1], local.shape[2], local.shape[3])
            far = far_colors[far.long()].permute(0, 1, 4, 2, 3).reshape(b, k * far_colors.shape[1], far.shape[2], far.shape[3])
        else:
            local = colors[local.long()].permute(0, 3, 1, 2)
            far = far_colors[far.long()].permute(0, 3, 1, 2)
        far = F.max_pool2d(far, self.pool)
        return self.trunk(torch.cat([self.local(local), self.far(far)], 1))

    def forward(self, frames):
        x = self.features(frames)
        return self.actor(x), self.critic(x).squeeze(1)
