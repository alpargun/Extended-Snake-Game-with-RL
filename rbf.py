"""Random Fourier features on RGB pixels: sklearn RBFSampler and its PyTorch equivalent."""
from pathlib import Path

import numpy as np
import torch
from sklearn.kernel_approximation import RBFSampler
from torch import nn

RBF_PATH = Path(__file__).with_name("rbf_mapping.npz")


def fit_rbf(n_components=32, gamma=1.0, seed=0, path=RBF_PATH):
    """Draws the mapping once and saves it. Training and inference load this file."""
    sampler = RBFSampler(gamma=gamma, n_components=n_components, random_state=seed)
    sampler.fit(np.zeros((1, 3)))  # only the input dimension matters
    np.savez(path, weights=sampler.random_weights_, offset=sampler.random_offset_,
             gamma=gamma, seed=seed)
    return sampler


class RBF(nn.Module):
    """z = sqrt(2/n) cos(x W + b) for RGB pixels x in [0, 1] on the last axis."""

    def __init__(self, path=RBF_PATH, keep_rgb=False):
        super().__init__()
        mapping = np.load(path)
        self.register_buffer("weights", torch.tensor(mapping["weights"], dtype=torch.float32))
        self.register_buffer("offset", torch.tensor(mapping["offset"], dtype=torch.float32))
        self.keep_rgb = keep_rgb
        self.out_channels = self.weights.shape[1] + (3 if keep_rgb else 0)

    def forward(self, x):
        z = (2 / self.weights.shape[1]) ** 0.5 * torch.cos(x @ self.weights + self.offset)
        return torch.cat([z, x], dim=-1) if self.keep_rgb else z


if __name__ == "__main__":
    # save the mapping, then compare the PyTorch module with sklearn
    sampler = fit_rbf()
    rbf = RBF()
    x = np.random.default_rng(0).random((10000, 3))
    diff = np.abs(rbf(torch.tensor(x, dtype=torch.float32)).numpy() - sampler.transform(x)).max()
    print("saved", RBF_PATH.name, "weights", tuple(rbf.weights.shape))
    print("max abs difference to sklearn:", diff)
    assert diff < 1e-5
    frames = torch.rand(2, 80, 80, 3)
    print("frames", tuple(frames.shape), "->", tuple(RBF(keep_rgb=True)(frames).shape))
