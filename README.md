# Accelerating Snake from Pixels (`Snake-v0`)

Deep reinforcement learning, imitation learning (DAgger), and latent world models for an accelerating 2D Snake game played from raw 80x80 RGB frames at 60 Hz.

![EgoResNet pixel policy on held-out maze 10003](videos/clone_rbf_sym_pool2_resnet_safe_seed10003.gif)

## Environment

- Board: 80x80 grid with walls (density 0.01) and one food pellet
- Physics: 60 Hz step rate, base speed 4 cells/s, acceleration 2 cells/s^2, max speed 512 cells/s, turning brakes back to base speed, growth +20 cells per food
- Actions: 5 discrete inputs (no input, up, down, left, right)
- Rewards and evaluation: +1 per food, -1 per collision, 60 s episodes (3,600 steps), evaluated on 50 held-out mazes (seeds 10000 to 10049) under both default start (length 5) and random safe start (length 5 to 40)
- Observations: 80x80x3 pixel frames only at inference (simulator state is used only for expert labels, perception labels, and evaluation)

## Key Results (50 Held-Out Mazes, 60 s Episodes)

| Agent | Seeds | Food (Default / Random) | Return (D / R) | Reaching 60 s |
|---|---:|---:|---:|---:|
| Random actions | 1 | 0.00 / 0.00 | -1.00 / -1.00 | 0 / 100 |
| Frame-stack PPO (raw RGB / RBF / + perception) | 1-3 | <= 0.02 / <= 0.02 | <= -0.98 / <= -0.98 | 0 / 100 |
| Ego-centered PPO from scratch (raw / RBF / + perception / cell-move) | 1-3 | <= 0.06 / <= 0.06 | <= 0.04 / <= -0.08 | 42-91 / 100 |
| 3-layer Ego CNN + 16 DAgger rounds (BFS expert) | 3 | 11.32 ± 0.41 / 11.03 ± 0.46 | 10.88 / 10.62 | 58 / 100 |
| 3-layer Ego CNN + 60 Hz PPO fine-tuning | 3 | 10.25 ± 0.62 / 10.30 ± 0.20 | 9.71 / 9.77 | 46 / 100 |
| 3-layer Ego CNN + cell-move KL-PPO | 3 | 10.96 ± 1.17 / 10.97 ± 0.88 | 10.40 / 10.51 | 49 / 100 |
| EgoResNet (`pool=2`) + 16 DAgger (`SafeTeacher`) | 3 | 14.27 ± 0.74 / 13.31 ± 1.13 | 13.92 / 12.95 | 65 / 100 |
| EgoResNet + cell-move KL-PPO | 3 | 13.47 ± 1.52 / 13.31 ± 0.83 | 13.00 / 12.91 | 57 / 100 |
| EgoResNet + 8-fold dihedral TTA | 3 | 15.75 ± 0.87 / 14.94 ± 1.89 | 15.46 / 14.58 | 67 / 100 |
| **3-seed EgoResNet ensemble + 8-fold TTA** | **3** | **16.54 ± 3.92 / 16.24 ± 3.97** | **16.30 / 15.96** | **74 / 100** |
| Scripted BFS expert (simulator access) | - | 18.30 ± 5.16 / 18.44 ± 4.68 | 18.00 / 18.04 | 65 / 100 |
| Scripted `SafeTeacher` (simulator access) | - | 18.26 ± 4.46 / 18.68 ± 3.83 | 18.14 / 18.58 | 89 / 100 |

The 3-seed EgoResNet ensemble with 8-fold test-time dihedral symmetry averaging reaches 90.4% of the scripted BFS expert on default starts and 88.1% on random starts with zero wall collisions across all 100 held-out episodes.

## Main Takeaways

1. **Head-centered perception fixes representation collapse:** Standard frame-stack CNNs fail to locate the single white head pixel on an 80x80 grid. Centering the frame on the head with a 31x31 local view and a pooled global view makes perception and survival learnable.
2. **PPO from scratch hits an exploration ceiling:** Across raw RGB, 32-dim random Fourier features (RBF), perception pretraining, action repeat, reward shaping, and cell-move decisions, PPO from random weights learns to survive up to 60 s without eating (<= 0.06 food).
3. **DAgger + 8-fold symmetry + EgoResNet closes the gap:** Imitating a space-aware teacher (`safe_teacher.py`) with 16 DAgger rounds, dihedral symmetry augmentation, a GroupNorm residual encoder (`pool=2`), and test-time symmetry averaging pushes performance to 16.54 / 16.24 food.
4. **Latent world model:** An action-conditioned cell-move latent world model trained with SIGReg predicts collisions 8 cell moves ahead (0.79 recall, 0.81 precision on held-out episodes), though depth-6 tree search does not surpass the cloned policy due to value noise and longer-horizon self-enclosures.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) (or pip with `pyproject.toml`).

```bash
uv sync
```

## Running Experiments

```bash
# 1. Fit and save the fixed 32-dim RBF mapping (already saved in rbf_mapping.npz)
uv run python rbf.py

# 2. Collect perception dataset and train ego-centered perception encoder
uv run python collect_data.py
uv run python perception.py --ego

# 3. Train PPO baselines (raw RGB, RBF, or RBF + perception)
uv run python train_ppo.py --ego --features rbf --seed 0

# 4. Train EgoResNet with 16 DAgger rounds on SafeTeacher
uv run python clone.py --arch resnet --pool 2 --safe-teacher --symmetry --rounds 16 --seed 0

# 5. Fine-tune with cell-move KL-anchored PPO
uv run python cell_ppo.py --arch resnet --pool 2 --safe-teacher --seed 0

# 6. Evaluate 8-fold TTA and 3-seed ensemble on the 50 held-out mazes
uv run python eval_tta.py --device mps

# 7. Render a rollout GIF of a saved policy on a held-out maze
uv run python play.py clone_rbf_sym_pool2_resnet_safe --gif 10003
```

## Repository Layout

- `snake.py`, `snake_env.py`, `snake_envs.py`, `visual_env.py`: `Snake-v0` simulator and Gymnasium visual wrapper
- `rbf.py`, `rbf_mapping.npz`: fixed 32-dim random Fourier feature mapping
- `collect_data.py`, `perception.py`: perception dataset generation and supervised encoder pretraining
- `ego_policy.py`: ego-centered CNN and GroupNorm `EgoResNet` architectures
- `train_ppo.py`, `finetune_ppo.py`, `cell_ppo.py`: 60 Hz and cell-move KL-anchored PPO training
- `clone.py`, `safe_teacher.py`, `eval_expert.py`: DAgger imitation learning and scripted BFS / space-aware teachers
- `evaluate.py`, `eval_tta.py`, `diagnose.py`, `play.py`: held-out evaluation, 8-fold TTA / ensemble inference, and GIF rendering
- `world_model.py`, `conv_world_model.py`, `collect_cells.py`, `cell_world_model.py`, `latent_world_model.py`, `plan_agent.py`, `plan_latent.py`, `visualize.py`: world models and latent tree-search planning
- `EXPERIMENTS.md`: full chronological experiment log (E01 to E77)
