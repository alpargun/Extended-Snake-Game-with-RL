# Summary tables from results/*.csv

Held-out evaluation on seeds 10000 to 10049 (50 episodes per protocol, default / random start).
Multi-seed rows report mean ± std across training seeds. Single-seed rows report mean ± std across episodes.

## Method summary

| Method | Seeds | Food (default / random) | Return (default / random) | Survival s (default / random) | Timeouts (/100) | Deaths (body / wall / boundary) |
|---|---|---|---|---|---|---|
| Random actions | 1 | 0.00 ± 0.00 / 0.00 ± 0.00 | -1.00 / -1.00 | 1.0 / 0.8 | 0 | 96 / 2 / 2 |
| Scripted BFS expert | 1 | 18.30 ± 5.16 / 18.44 ± 4.68 | 18.00 / 18.04 | 55.9 / 55.6 | 65 | 33 / 2 / 0 |
| Frame-stack PPO, raw RGB (3M) | 3 | 0.01 ± 0.01 / 0.00 ± 0.00 | -0.99 / -1.00 | 6.7 / 4.9 | 0.0 | 1.7 / 27.0 / 71.3 |
| Frame-stack PPO, RBF (3M) | 3 | 0.00 ± 0.00 / 0.01 ± 0.01 | -1.00 / -0.99 | 7.4 / 5.5 | 0.0 | 6.3 / 33.3 / 60.3 |
| Ego PPO from scratch, raw RGB (3M) | 1 | 0.00 ± 0.00 / 0.02 ± 0.14 | -0.02 / -0.24 | 58.9 / 48.9 | 86 | 3 / 5 / 6 |
| Ego PPO from scratch, RBF (3M) | 3 | 0.02 ± 0.02 / 0.03 ± 0.01 | -0.23 / -0.56 | 50.2 / 34.3 | 57.7 | 1.0 / 11.0 / 30.3 |
| Ego perception + PPO (3M) | 3 | 0.03 ± 0.02 / 0.02 ± 0.00 | 0.00 / -0.31 | 58.3 / 46.3 | 81.7 | 1.7 / 8.7 / 8.0 |
| Cell-move PPO from scratch, RBF (500k moves) | 1 | 0.02 ± 0.14 / 0.06 ± 0.24 | -0.02 / -0.08 | 57.9 / 53.3 | 91 | 3 / 2 / 4 |
| Cloning + 16 DAgger (E42 settings) | 3 | 11.32 ± 0.34 / 11.03 ± 0.38 | 10.88 / 10.62 | 51.5 / 51.9 | 57.7 | 32.7 / 7.0 / 2.7 |
| 60 Hz PPO on cloned (3M, lr 1e-5) | 3 | 10.25 ± 0.51 / 10.30 ± 0.17 | 9.71 / 9.77 | 48.8 / 49.6 | 46.3 | 35.7 / 15.7 / 2.3 |
| Cell-move KL-PPO on cloned (500k moves) | 3 | 10.96 ± 0.95 / 10.97 ± 0.72 | 10.40 / 10.51 | 48.9 / 50.8 | 49.0 | 33.7 / 14.7 / 2.7 |
| Latent WM search, margin 0.1 | 1 | 6.78 ± 2.87 / 6.28 ± 3.26 | 6.26 / 5.66 | 48.5 / 46.0 | 43 | 43 / 13 / 1 |
| Latent WM search, margin 0.1, pw 0.3 | 1 | 9.68 ± 4.60 / 9.30 ± 3.34 | 9.22 / 8.68 | 47.1 / 47.6 | 46 | 30 / 20 / 4 |
| Latent WM search, margin 0.1, pw 0.6 | 1 | 9.08 ± 4.44 / 9.18 ± 3.92 | 8.48 / 8.62 | 43.4 / 45.7 | 42 | 32 / 20 / 6 |
| Latent WM clean-value search, margin 0.1, pw 0.3 | 1 | 9.30 ± 4.34 / 9.20 ± 4.40 | 8.70 / 8.72 | 47.5 / 45.9 | 46 | 37 / 17 / 0 |

## Per-seed breakdown

| Method | Run | Food (default / random) | Return (default / random) | Survival s (default / random) | Timeouts (/100) | Deaths (body / wall / boundary) |
|---|---|---|---|---|---|---|
| Random actions | `random` | 0.00 ± 0.00 / 0.00 ± 0.00 | -1.00 / -1.00 | 1.0 / 0.8 | 0 | 96 / 2 / 2 |
| Scripted BFS expert | `expert` | 18.30 ± 5.16 / 18.44 ± 4.68 | 18.00 / 18.04 | 55.9 / 55.6 | 65 | 33 / 2 / 0 |
| Frame-stack PPO, raw RGB (3M) | `ppo_raw_seed0` | 0.02 ± 0.14 / 0.00 ± 0.00 | -0.98 / -1.00 | 6.3 / 5.5 | 0 | 0 / 34 / 66 |
| Frame-stack PPO, raw RGB (3M) | `ppo_raw_seed1` | 0.00 ± 0.00 / 0.00 ± 0.00 | -1.00 / -1.00 | 7.0 / 4.0 | 0 | 0 / 25 / 75 |
| Frame-stack PPO, raw RGB (3M) | `ppo_raw_seed2` | 0.00 ± 0.00 / 0.00 ± 0.00 | -1.00 / -1.00 | 6.8 / 5.4 | 0 | 5 / 22 / 73 |
| Frame-stack PPO, RBF (3M) | `ppo_rbf_seed0` | 0.00 ± 0.00 / 0.00 ± 0.00 | -1.00 / -1.00 | 8.2 / 5.5 | 0 | 0 / 42 / 58 |
| Frame-stack PPO, RBF (3M) | `ppo_rbf_seed1` | 0.00 ± 0.00 / 0.02 ± 0.14 | -1.00 / -0.98 | 7.7 / 5.8 | 0 | 19 / 31 / 50 |
| Frame-stack PPO, RBF (3M) | `ppo_rbf_seed2` | 0.00 ± 0.00 / 0.00 ± 0.00 | -1.00 / -1.00 | 6.3 / 5.1 | 0 | 0 / 27 / 73 |
| Ego PPO from scratch, raw RGB (3M) | `ppo_ego_raw_scratch_seed0` | 0.00 ± 0.00 / 0.02 ± 0.14 | -0.02 / -0.24 | 58.9 / 48.9 | 86 | 3 / 5 / 6 |
| Ego PPO from scratch, RBF (3M) | `ppo_ego_rbf_scratch_seed0` | 0.00 ± 0.00 / 0.02 ± 0.14 | -0.40 / -0.74 | 45.9 / 28.4 | 42 | 3 / 17 / 38 |
| Ego PPO from scratch, RBF (3M) | `ppo_ego_rbf_scratch_seed1` | 0.04 ± 0.20 / 0.04 ± 0.20 | -0.02 / -0.58 | 58.1 / 32.6 | 66 | 0 / 12 / 22 |
| Ego PPO from scratch, RBF (3M) | `ppo_ego_rbf_scratch_seed2` | 0.02 ± 0.14 / 0.04 ± 0.20 | -0.28 / -0.36 | 46.6 / 41.8 | 65 | 0 / 4 / 31 |
| Ego perception + PPO (3M) | `ppo_ego_rbf_scratch_perception_seed0` | 0.04 ± 0.20 / 0.02 ± 0.14 | -0.02 / -0.28 | 57.0 / 46.3 | 82 | 1 / 15 / 2 |
| Ego perception + PPO (3M) | `ppo_ego_rbf_scratch_perception_seed1` | 0.06 ± 0.24 / 0.02 ± 0.14 | 0.04 / -0.34 | 58.9 / 47.5 | 81 | 3 / 6 / 10 |
| Ego perception + PPO (3M) | `ppo_ego_rbf_scratch_perception_seed2` | 0.00 ± 0.00 / 0.02 ± 0.14 | -0.02 / -0.32 | 58.9 / 45.1 | 82 | 1 / 5 / 12 |
| Cell-move PPO from scratch, RBF (500k moves) | `cell_ppo_ego_rbf_scratch_pool4_shaping2_seed0` | 0.02 ± 0.14 / 0.06 ± 0.24 | -0.02 / -0.08 | 57.9 / 53.3 | 91 | 3 / 2 / 4 |
| Cloning + 16 DAgger (E42 settings) | `clone_rbf_sym_pool4` | 11.38 ± 4.08 / 11.20 ± 3.95 | 10.88 / 10.74 | 50.0 / 50.7 | 52 | 38 / 10 / 0 |
| Cloning + 16 DAgger (E42 settings) | `clone_rbf_sym_pool4_seed1` | 10.88 ± 3.77 / 11.38 ± 4.03 | 10.36 / 10.96 | 49.6 / 51.8 | 53 | 36 / 5 / 6 |
| Cloning + 16 DAgger (E42 settings) | `clone_rbf_sym_pool4_seed2` | 11.70 ± 3.72 / 10.50 ± 3.60 | 11.40 / 10.16 | 55.0 / 53.2 | 68 | 24 / 6 / 2 |
| 60 Hz PPO on cloned (3M, lr 1e-5) | `ppo_ego_rbf_sym_pool4_seed0` | 10.96 ± 3.93 / 10.52 ± 3.75 | 10.48 / 9.96 | 50.6 / 48.8 | 48 | 34 / 14 / 4 |
| 60 Hz PPO on cloned (3M, lr 1e-5) | `ppo_ego_rbf_sym_pool4_seed1` | 9.80 ± 4.58 / 10.12 ± 4.43 | 9.18 / 9.56 | 45.3 / 47.7 | 41 | 37 / 22 / 0 |
| 60 Hz PPO on cloned (3M, lr 1e-5) | `ppo_ego_rbf_sym_pool4_seed2` | 10.00 ± 4.11 / 10.26 ± 4.16 | 9.46 / 9.80 | 50.6 / 52.2 | 50 | 36 / 11 / 3 |
| Cell-move KL-PPO on cloned (500k moves) | `cell_ppo_ego_rbf_sym_pool4_seed0` | 12.24 ± 3.64 / 11.58 ± 3.40 | 11.76 / 11.20 | 52.2 / 53.2 | 57 | 25 / 15 / 3 |
| Cell-move KL-PPO on cloned (500k moves) | `cell_ppo_ego_rbf_sym_pool4_seed1` | 9.96 ± 4.24 / 9.96 ± 3.97 | 9.40 / 9.36 | 46.1 / 46.2 | 42 | 39 / 18 / 1 |
| Cell-move KL-PPO on cloned (500k moves) | `cell_ppo_ego_rbf_sym_pool4_seed2` | 10.68 ± 3.31 / 11.38 ± 3.65 | 10.04 / 10.98 | 48.5 / 53.1 | 48 | 37 / 11 / 4 |
| Latent WM search, margin 0.1 | `plan_latent_world_model_depth6_margin0.1` | 6.78 ± 2.87 / 6.28 ± 3.26 | 6.26 / 5.66 | 48.5 / 46.0 | 43 | 43 / 13 / 1 |
| Latent WM search, margin 0.1, pw 0.3 | `plan_latent_world_model_depth6_margin0.1_pw0.3` | 9.68 ± 4.60 / 9.30 ± 3.34 | 9.22 / 8.68 | 47.1 / 47.6 | 46 | 30 / 20 / 4 |
| Latent WM search, margin 0.1, pw 0.6 | `plan_latent_world_model_depth6_margin0.1_pw0.6` | 9.08 ± 4.44 / 9.18 ± 3.92 | 8.48 / 8.62 | 43.4 / 45.7 | 42 | 32 / 20 / 6 |
| Latent WM clean-value search, margin 0.1, pw 0.3 | `plan_latent_world_model_cleanval_depth6_margin0.1_pw0.3` | 9.30 ± 4.34 / 9.20 ± 4.40 | 8.70 / 8.72 | 47.5 / 45.9 | 46 | 37 / 17 / 0 |

## Temporal ego perception (4-frame stack + pre-pool, seed 0)

Pretraining time: 27.7 min (5,000 steps).

| Metric | Value |
|---|---|
| Head error (cells) | 2.97 (mean baseline 16.33) |
| Direction accuracy | 0.925 (majority 0.358) |
| Speed error (cells/s) | 1.31 (mean baseline 2.01) |
| Acceleration error (cells/s^2) | 1.24 (mean baseline 1.89) |
| Collision recall (none / wall / body / boundary) | 0.989 / 0.857 / 0.000 / 1.000 |
| Collision precision (none / wall / body / boundary) | 1.000 / 0.099 / 0.000 / 0.261 |
