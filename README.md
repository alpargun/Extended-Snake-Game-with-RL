# Accelerating Snake from Pixels

Pixel-only RL, DAgger imitation, and latent world models for an accelerating 2D Snake environment (`Snake-v0`, 80x80 board, 60 Hz, procedurally generated walls every episode).

Each episode generates a new random maze from a seed. Below are three unseen test mazes (from the held-out test set, seeds `10000` to `10049`) played from raw RGB frames only, with no simulator state at inference:

| Default start (test seed 10003) | Default start (test seed 10028) | Random start (test seed 10014) |
|---|---|---|
| ![Test seed 10003](videos/clone_rbf_sym_pool2_resnet_safe_seed10003.gif) | ![Test seed 10028](videos/clone_rbf_sym_pool2_resnet_safe_seed10028.gif) | ![Test seed 10014](videos/clone_rbf_sym_pool2_resnet_safe_seed10014_random.gif) |

## Task

- 80x80 grid with random walls (density 0.01) and one food pellet
- 60 Hz physics: starts at 4 cells/s, accelerates at 2 cells/s^2 (up to 512), turning brakes back to 4 cells/s, eating adds 20 cells
- 5 discrete actions: no input, up, down, left, right
- +1 per food, -1 per collision, 60 s episode cap (3,600 steps)
- Evaluated on 50 held-out seeds (`10000` to `10049`) under two start protocols: default start (length 5) and random safe start (length 5 to 40)

## Results

50 held-out mazes per protocol (100 episodes per seed), default / random start:

| Agent | Seeds | Food (D / R) | Return (D / R) | Reaching 60 s |
|---|---:|---:|---:|---:|
| Random actions | 1 | 0.00 / 0.00 | -1.00 / -1.00 | 0 / 100 |
| Frame-stack PPO (raw RGB, RBF, or RBF + perception) | 1-3 | <= 0.02 / <= 0.02 | <= -0.98 / <= -0.98 | 0 / 100 |
| Ego-centered PPO from scratch (all variants) | 1-3 | <= 0.06 / <= 0.06 | <= 0.04 / <= -0.08 | 42-91 / 100 |
| 3-layer Ego CNN + 16 DAgger rounds (BFS expert) | 3 | 11.32 ± 0.41 / 11.03 ± 0.46 | 10.88 / 10.62 | 58 / 100 |
| 3-layer Ego CNN + 60 Hz PPO fine-tuning | 3 | 10.25 ± 0.62 / 10.30 ± 0.20 | 9.71 / 9.77 | 46 / 100 |
| 3-layer Ego CNN + cell-move KL-PPO | 3 | 10.96 ± 1.17 / 10.97 ± 0.88 | 10.40 / 10.51 | 49 / 100 |
| EgoResNet (`pool=2`) + 16 DAgger (`SafeTeacher`) | 3 | 14.27 ± 0.74 / 13.31 ± 1.13 | 13.92 / 12.95 | 65 / 100 |
| EgoResNet + cell-move KL-PPO | 3 | 13.47 ± 1.52 / 13.31 ± 0.83 | 13.00 / 12.91 | 57 / 100 |
| EgoResNet + 8-fold dihedral TTA | 3 | 15.75 ± 0.87 / 14.94 ± 1.89 | 15.46 / 14.58 | 67 / 100 |
| **3-seed EgoResNet ensemble + 8-fold TTA** | **3** | **16.54 ± 3.92 / 16.24 ± 3.97** | **16.30 / 15.96** | **74 / 100** |
| Scripted BFS expert (simulator access) | - | 18.30 ± 5.16 / 18.44 ± 4.68 | 18.00 / 18.04 | 65 / 100 |
| Scripted `SafeTeacher` (simulator access) | - | 18.26 ± 4.46 / 18.68 ± 3.83 | 18.14 / 18.58 | 89 / 100 |

The 3-seed EgoResNet ensemble with 8-fold test-time symmetry averaging gets 90.4% of the BFS expert on default starts and 88.1% on random starts, with 0 wall collisions across all 100 held-out episodes.

## What worked and what did not

Standard frame-stack CNNs could not locate the single white head pixel on an 80x80 grid and collapsed to constant predictions during perception pretraining. Shifting the frame so the head is always centered (31x31 local crop plus a pooled global view) fixed perception and let PPO survive up to 60 s, though PPO from random weights still settled into a safe survival policy that rarely ate (<= 0.06 food even with RBF features, pretraining, action repeat, shaping, or cell-move decisions).

Imitating a scripted expert with 16 rounds of DAgger and 8-fold dihedral symmetry augmentation broke past that ceiling. Switching from a shortest-path BFS teacher to a flood-fill space-aware teacher (`safe_teacher.py`), upgrading the backbone to a GroupNorm ResNet with 2x2 global pooling (`ego_policy.py`), and averaging logits across the 8 board symmetries at test time (`eval_tta.py`) brought the pixel policy to 16.54 / 16.24 food.

We also built a cell-move latent world model trained with SIGReg (`latent_world_model.py`). It predicts collisions 8 cell moves ahead on held-out episodes (0.79 recall, 0.81 precision), though depth-6 tree search (`plan_latent.py`) did not beat the cloned policy because value-head noise outweighed small move differences and self-enclosures usually close further than 6 moves out.

## Setup and usage

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Common runs:

```bash
# Fit the fixed 32-dim RBF mapping (already saved in rbf_mapping.npz)
uv run python rbf.py

# Collect perception data and pretrain the ego-centered encoder
uv run python collect_data.py
uv run python perception.py --ego

# Train frame-stack PPO baseline
uv run python train_ppo.py --method rbf --seed 0 --steps 3000000

# Train EgoResNet with 16 DAgger rounds on SafeTeacher
uv run python clone.py --arch resnet --pool 2 --safe-teacher --symmetry --dagger 16 --seed 0

# Fine-tune with cell-move KL-anchored PPO
uv run python cell_ppo.py --arch resnet --pool 2 --safe-teacher --symmetry --seed 0

# Run 8-fold TTA and 3-seed ensemble evaluation on the 50 held-out mazes
uv run python eval_tta.py --device mps

# Record a rollout GIF on a held-out maze
uv run python play.py clone_rbf_sym_pool2_resnet_safe --gif 10003
```

## Files

- `snake.py`, `snake_env.py`, `snake_envs.py`, `visual_env.py`: `Snake-v0` simulator and pixel wrapper
- `rbf.py`, `rbf_mapping.npz`: fixed 32-dim random Fourier feature mapping
- `collect_data.py`, `perception.py`: perception dataset and supervised pretraining
- `ego_policy.py`: ego-centered CNN and GroupNorm `EgoResNet`
- `train_ppo.py`, `finetune_ppo.py`, `cell_ppo.py`: 60 Hz PPO and cell-move KL-PPO
- `clone.py`, `safe_teacher.py`, `eval_expert.py`: DAgger training and scripted teachers
- `evaluate.py`, `eval_tta.py`, `diagnose.py`, `play.py`: held-out evaluation, TTA/ensemble eval, and GIF export
- `world_model.py`, `conv_world_model.py`, `collect_cells.py`, `cell_world_model.py`, `latent_world_model.py`, `plan_agent.py`, `plan_latent.py`, `visualize.py`: world models and latent planning
- `scripts/`: batch launcher scripts for multi-seed and overnight runs
- `EXPERIMENTS.md`: chronological log of runs E01 to E77
