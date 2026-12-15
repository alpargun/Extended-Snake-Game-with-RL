"""Test-time 8-fold dihedral symmetry averaging (TTA) and multi-seed ensemble evaluation for EgoResNet."""
import argparse

import numpy as np
import torch

from clone import to_index
from ego_policy import EgoPolicy
from evaluate import EVAL_SEEDS, evaluate
from train_ppo import RUNS

INV_H = [0, 2, 1, 3, 4]
INV_W = [0, 1, 2, 4, 3]
INV_T = [0, 3, 4, 1, 2]
PERMS = [(fh, fw, tr) for fh in (False, True) for fw in (False, True) for tr in (False, True)]


class EnsembleTTAAgent:
    """Evaluates one or more EgoPolicy checkpoints from pixels only, optionally with 8-fold TTA."""

    def __init__(self, policies, use_tta=True, device="mps"):
        self.policies = [p.to(device).eval() for p in policies]
        self.use_tta = use_tta
        self.device = device
        self.last_frame = None
        self.last_action = 0

    def reset(self, seed):
        self.last_frame = None
        self.last_action = 0

    @torch.no_grad()
    def act(self, frame):
        # Exact frame-equality cache: avoids redundant forward passes when pixels have not changed.
        if self.last_frame is not None and np.array_equal(frame, self.last_frame):
            return self.last_action
        self.last_frame = frame.copy()
        f = torch.tensor(to_index(frame), device=self.device)

        if self.use_tta:
            batch = []
            for fh, fw, tr in PERMS:
                x = f
                if fh:
                    x = x.flip(0)
                if fw:
                    x = x.flip(1)
                if tr:
                    x = x.transpose(0, 1)
                batch.append(x)
            stack = torch.stack(batch)
            total = torch.zeros(5)
            for pol in self.policies:
                logits = pol(stack)[0].cpu()
                for lg, (fh, fw, tr) in zip(logits, PERMS):
                    if tr:
                        lg = lg[INV_T]
                    if fw:
                        lg = lg[INV_W]
                    if fh:
                        lg = lg[INV_H]
                    total += lg
        else:
            x = f[None]
            total = torch.zeros(5)
            for pol in self.policies:
                total += pol(x)[0][0].cpu()

        self.last_action = int(total.argmax())
        return self.last_action


def load_resnet(seed):
    name = f"clone_rbf_sym_pool2_resnet_safe{f'_seed{seed}' if seed else ''}"
    ckpt = RUNS / name / "policy.pt"
    if not ckpt.exists():
        return None
    pol = EgoPolicy(use_rbf=True, pool=2, arch="resnet")
    pol.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return pol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    seeds = EVAL_SEEDS[:args.episodes]
    loaded = []
    for s in (0, 1, 2):
        pol = load_resnet(s)
        if pol is not None:
            loaded.append((s, pol))
            print(f"Loaded EgoResNet seed {s}", flush=True)

    # 1. Per-seed 8-fold TTA (start with seed 0, then any other available seeds)
    for s, pol in loaded:
        print(f"\n=== EgoResNet seed {s} + 8-fold TTA ===", flush=True)
        evaluate(EnsembleTTAAgent([pol], use_tta=True, device=args.device),
                 f"resnet_safe_seed{s}_tta", seeds=seeds)

    # 2. Multi-seed ensemble (without and with 8-fold TTA)
    if len(loaded) >= 2:
        k = len(loaded)
        pols = [pol for _, pol in loaded]
        print(f"\n=== EgoResNet {k}-seed ensemble ===", flush=True)
        evaluate(EnsembleTTAAgent(pols, use_tta=False, device=args.device),
                 f"resnet_safe_ensemble{k}", seeds=seeds)
        print(f"\n=== EgoResNet {k}-seed ensemble + 8-fold TTA ===", flush=True)
        evaluate(EnsembleTTAAgent(pols, use_tta=True, device=args.device),
                 f"resnet_safe_ensemble{k}_tta", seeds=seeds)


if __name__ == "__main__":
    main()
