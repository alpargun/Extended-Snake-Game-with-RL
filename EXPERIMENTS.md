# Experiment log

Held-out evaluation: seeds 10000 to 10049, 60 s limit, env reward, 60 Hz, most probable action.
Two start protocols: default start / random safe start with length 5 to 40.
Numbers are mean ± standard deviation over episodes, one training seed unless stated.
"Food a / b" means default start / random start.

## Data

| ID | Dataset | Content | Files |
|---|---|---|---|
| D1 | 400 episodes, 600 steps max | 183,811 train frames, 232 food eaten, mean speed 8.3 cells/s | `data_v1/` |
| D2 | 1,500 episodes, 300 steps max | 405,395 train frames, 203 food eaten, 40,666 validation and 41,154 test frames | `data/` |

Episode mix in both: scripted expert, expert with 10% random actions, wanderer, wanderer. Half use random starts.
Collision-risk labels in D2 train: wall 343, body 206, boundary 489 of 405,395.

## Baselines without imitation

| ID | Method | Setup | Result | Files |
|---|---|---|---|---|
| E01 | Random actions | 50 episodes per protocol | Food 0.00 / 0.00. Survival 1.0 s / 0.8 s. Ends by body collision in 96 of 100 | `results/random.csv` |
| E02 | PPO, frame-stack CNN, raw RGB, env reward | 250k steps, 8 envs | 3 food in 999 training episodes. Held-out food 0.00 / 0.00, survival 4.4 s / 4.1 s | `runs_unshaped/ppo_raw_seed0` |
| E03 | E02 with potential-based shaping | 1M steps | 15 food in 2,890 training episodes. Held-out food 0.00 / 0.02, survival 4.6 s / 3.9 s | `runs_60hz_shaped/ppo_raw_seed0` |
| E04 | E03 with a larger budget | Stopped at 21.5M of 30M steps | 203 food in 30,657 training episodes, 0.005 to 0.011 per episode throughout. Episode length grew from 455 to 845 steps. No final evaluation | `runs/ppo_raw_seed0` |
| E21 | PPO from scratch, ego-centered policy, raw RGB, shaped | 3M steps, 16 envs, lr 2.5e-4 | Food 0.00 / 0.02. Survival 58.9 s / 48.9 s. 86 of 100 episodes reach the time limit. 12 food in 4,336 training episodes | `runs/ppo_ego_raw_scratch_seed0` |
| E22 | PPO from scratch, ego-centered policy, RBF, shaped | 3M steps, same settings as E21 | Food 0.00 / 0.02. Survival 45.9 s / 28.4 s. 42 of 100 episodes reach the time limit. 32 food in 4,526 training episodes | `runs/ppo_ego_rbf_scratch_seed0` |

## World models

Validation numbers at step 10,000. Head and food: share of frames with the pixel reconstructed, one step ahead / 24 steps open loop.

| ID | Latent | Objective | Data | Head | Food | Other | Files |
|---|---|---|---|---|---|---|---|
| E05 | Vector RSSM | Reconstruction | D1 | 0.00 | 0.00 | Collapsed. KL at the free-bits floor, direction at chance. Stopped at step 4,400 | `runs_v1/world_model_recon` |
| E06 | Vector RSSM | JEPA (SIGReg) | D1 | 0.005 | 0.000 | Decoder loss 508 validation vs 267 train. SIGReg 419 to 65 | `runs_v1/world_model_jepa` |
| E07 | Spatial ConvGRU | Reconstruction | D1 | 0.78 / 0.67 | 0.63 / 0.61 | Loss 72 train vs 387 validation. Direction 2.34. Reward recall 0.00 | `runs_v1/conv_world_model_recon` |
| E08 | Spatial ConvGRU | JEPA (SIGReg) | D1 | 0.50 / 0.38 | 0.42 / 0.32 | Direction 0.89. SIGReg 33 | `runs_v1/conv_world_model_jepa` |
| E09 | Spatial ConvGRU | Reconstruction | D2 | 0.86 / 0.77 | 0.89 / 0.87 | Loss 92 train vs 197 validation. Direction 1.65. Reward recall 0.10 | `runs/conv_world_model_recon` |
| E10 | Spatial ConvGRU | JEPA (SIGReg) | D2 | 0.59 / 0.44 | 0.76 / 0.69 | Direction 0.54. SIGReg 32. Reward recall 0.00 | `runs/conv_world_model_jepa` |

Direction is a cross-entropy, 1.39 is chance. For JEPA the decoder is trained on detached latents, so head and food are a probe.
E07 to E10 use pixel loss weights 1 / 10 / 100 (background / wall and body / food and head). E09 and E10 add reward class weights.
Rollout figure for E09: `runs/conv_world_model_recon/rollout.png`. Walls, food and snake position are right. The imagined head spreads over several cells and barely moves in 24 steps.

## Imitation

Expert reference: holding the expert's direction scores 17.8 food per 60 s on 12 held-out seeds (quick test, not saved to a file).

| ID | Policy input | Labels | Training | Episodes | Food | Survival | Files |
|---|---|---|---|---|---|---|---|
| E11 | Frozen world-model state (E09) | Press once | Cloning | 20 | 0.00 / 0.00 | 4.7 s / 4.5 s | `runs_v1/clone_recon_press_once.csv` |
| E12 | Frozen world-model state (E10) | Press once | Cloning | 20 | 0.00 / 0.00 | 6.1 s / 5.4 s | `runs_v1/clone_state_jepa_press_once.csv` |
| E13 | Frozen world-model state (E09) | Hold direction | Cloning | 20 | 0.00 / 0.00 | 7.5 s / 5.4 s | `runs_v1/clone_state_recon_held.csv` |
| E14 | Ego-centered frame, RBF | Hold direction | Cloning, 5k steps | 20 | 2.00 ± 1.82 / 1.95 ± 1.75 | 18.4 s / 20.9 s | `runs_v1/clone_rbf_bc_only` |
| E15 | Ego-centered frame, RBF | Hold direction | Cloning + 3 DAgger rounds | 20 | 3.70 ± 3.15 / 3.35 ± 3.00 | 31.8 s / 31.1 s | Overwritten, numbers from the run |
| E16 | Ego-centered frame, RBF | Hold direction, ties by visible motion | Cloning + 6 DAgger rounds | 50 | 5.02 ± 3.07 / 4.48 ± 2.76 | 35.7 s / 38.2 s | `runs_v1/clone_rbf_dagger6` |
| E17 | Ego-centered frame, raw RGB | Same as E16 | Cloning + 6 DAgger rounds | 20 | 3.65 ± 2.61 / 2.95 ± 2.60 | 27.6 s / 23.2 s | `runs_v1/clone_raw_dagger6` |
| E23 | Ego-centered frame, RBF, far view at full detail (strided convolutions, no pooling) | Same as E16 | Cloning, stopped in DAgger round 1 | 100 (training seeds) | 0.14 | | `runs_v1/clone_rbf_full_far_view` |
| E24 | Ego-centered frame, RBF (network of E16) | Same as E16 | Cloning + 8 DAgger rounds of 100 full 60 s episodes, one frame per cell move | 20 | 5.85 ± 2.67 / 5.00 ± 3.94 | 43.7 s / 38.1 s | `runs_v1/clone_rbf_dagger8` |
| E26 | Same as E24, trained on random mirror images and rotations (`--symmetry`) | Same as E16 | Cloning + 1 DAgger round (short check) | 5 | 6.00 ± 3.16 / 5.20 ± 2.32 | 47.8 s / 30.6 s | `runs_v1/clone_rbf_sym_check` |

E23: training loss 0.07, validation accuracy fell from 0.73 to 0.64 (turn rows 0.32). The network memorized the training mazes. E14 reaches 0.93 with the pooled far view.
E24: 357k frames in total. The disagreement with the expert on the policy's own frames stayed between 0.21 and 0.25 in all 8 rounds while food per round rose from 2.4 to 5.6. Diagnosis on 60 other seeds: 6.47 food, disagreement 0.218, 0.302 for snakes longer than 105 cells.
E26 against E24 at the same point: validation accuracy after cloning 0.953 vs 0.928 (turn rows 0.876 vs 0.832), food in DAgger round 1 3.05 vs 2.38, disagreement 0.212 vs 0.248. Only 5 held-out episodes, so the food score is a hint.

E14: validation accuracy 0.931, on turn rows 0.844. E16: the policy disagrees with the expert on about 19% of the frames it visits itself.
Label test: a player that follows the label 93% of the time and presses randomly otherwise scores 1.3 food per 30 s, against 9.3 at 100% (6 episodes).

## Diagnosis of the cloned policy (E16)

60 episodes on seeds 60000 to 60059, policy played next to the expert's labels. 5.53 food per episode, 43 deaths.
File: `runs_v1/clone_rbf_dagger6/diagnosis.txt`

| Split | Disagreement with the expert |
|---|---|
| All steps | 21.2% |
| Food inside / outside the 31x31 local view | 15.3% / 23.3% |
| Speed under 6 / 6 to 9 / 9 to 12 / over 12 cells/s | 40.0% / 27.0% / 16.4% / 11.3% |
| Snake length up to 25 / 26 to 65 / 66 to 105 / over 105 | 14.5% / 12.3% / 23.6% / 32.2% |

Deaths: body 25 (mean length 129), wall 17 (mean length 107), boundary 1. The policy had disagreed with the expert in the 30 steps before 40 of the 43 deaths.

## PPO on the cloned policy

| ID | Start | Reward | PPO settings | Food | Survival | Time limit reached | Files |
|---|---|---|---|---|---|---|---|
| E18 | E16 | Env reward | 8 envs x 512 steps, lr 3e-5, 1M steps | 3.88 ± 2.91 / 3.42 ± 2.03 | 41.6 s / 39.8 s | 30 of 100 | `runs_v1/ppo_ego_rbf_seed0_env_reward` |
| E19 | E16 | Shaped | 16 envs x 1024 steps, lr 1e-5, 3M steps | 5.58 ± 2.90 / 4.76 ± 2.87 | 43.8 s / 43.2 s | 44 of 100 | `runs_v1/ppo_ego_rbf_seed0_shaped` |
| E20 | E17 (raw RGB) | Shaped | Same as E19 | 4.48 ± 2.77 / 4.22 ± 2.49 | 37.0 s / 32.8 s | 19 of 100 | `runs_v1/ppo_ego_raw_seed0_shaped` |
| E25 | E24 | Shaped | Same as E19 | 6.26 ± 3.53 / 6.08 ± 3.87 | 39.6 s / 42.5 s | 30 of 100 | `runs_v1/ppo_ego_rbf_seed0_dagger8` |

50 episodes per protocol. E16 on the same episodes: 26 of 100 reach the time limit.

## Do we need action repeat, and do we need imitation?

Ego-centered policy, RBF, shaped reward, 3M decisions, seed 0. Food default / random start, 50 episodes each.

| | PPO from scratch | Cloning + DAgger, then PPO |
|---|---|---|
| 60 Hz (repeat 1) | E22: 0.00 / 0.02 | E25: 6.26 / 6.08 |
| Action repeat 4 | E27: 0.04 / 0.06 | E28: 4.90 / 4.62 |

E27 and E28 use gamma 0.997^4 per decision, so the horizon in game time is the same as at 60 Hz. E28 starts from the policy of E24.

| ID | Survival | Time limit reached | Deaths (body / wall / boundary) | Files |
|---|---|---|---|---|
| E22 | 45.9 s / 28.4 s | 42 of 100 | | `runs/ppo_ego_rbf_scratch_seed0` |
| E25 | 39.6 s / 42.5 s | 30 of 100 | 41 / 20 / 9 | `runs_v1/ppo_ego_rbf_seed0_dagger8` |
| E27 | 60.0 s / 56.0 s | 94 of 100 | 4 / 1 / 1 | `runs_v1/ppo_ego_rbf_scratch_repeat4_seed0` |
| E28 | 33.4 s / 30.2 s | 19 of 100 | 32 / 40 / 9 | `runs_v1/ppo_ego_rbf_repeat4_seed0` |

Action repeat: no gain in either column. From scratch the agent survives longer and still does not eat (training food stayed below 0.11 for all 3M decisions). After imitation it eats less and hits walls twice as often as at 60 Hz.
Imitation: needed with these settings, 0.02 to 0.06 food from scratch against 4.6 to 6.3 after cloning.

Stronger shaping from scratch at 60 Hz (same settings as E22, shaping term scaled):

| ID | Shaping scale | Food | Survival | Deaths (body / wall / boundary) | Time limit reached | Files |
|---|---|---|---|---|---|---|
| E22 | 1 | 0.00 / 0.02 | 45.9 s / 28.4 s | | 42 of 100 | `runs/ppo_ego_rbf_scratch_seed0` |
| E29 | 4 | 0.00 / 0.02 | 23.0 s / 10.7 s | 0 / 18 / 70 | 12 of 100 | `runs_v1/ppo_ego_rbf_scratch_shaping4_seed0` |
| E30 | 16 | 0.04 / 0.00 | 23.4 s / 9.0 s | 0 / 4 / 86 | 10 of 100 | `runs_v1/ppo_ego_rbf_scratch_shaping16_seed0` |

A stronger shaping term does not make PPO eat. Training food stayed at or below 0.02 in both runs. The agents survive for a shorter time and most episodes end at the board edge. Log: `runs_v1/shaping_run.log`.
Log of both runs: `runs_v1/repeat_run.log`.

## Symmetry augmentation

| ID | Method | Food | Survival | Time limit reached | Files |
|---|---|---|---|---|---|
| E31 | E24 trained on random mirror images and rotations, cloning + 8 DAgger rounds | 8.82 ± 4.10 / 8.60 ± 3.91 | 53.8 s / 51.5 s | 64 of 100 | `runs_v1/night/clone_rbf_sym` |
| E32 | PPO on E31, same settings as E25 | 9.50 ± 3.86 / 9.00 ± 3.78 | 51.3 s / 50.5 s | 55 of 100 | `runs_v1/night/ppo_ego_rbf_sym_seed0` |
| E40 | E31 with 16 DAgger rounds | 10.58 ± 4.29 / 11.24 ± 3.21 | 53.0 s / 56.4 s | 70 of 100 | `runs_v1/clone_rbf_sym_dagger16` |
| E41 | E31 with the far view pooled 4x4 instead of 8x8, 8 DAgger rounds | 10.18 ± 3.45 / 10.06 ± 3.33 | 50.2 s / 52.6 s | 53 of 100 | `runs_v1/clone_rbf_sym_pool4_dagger8` |
| E42 | E40 and E41 together: far view pooled 4x4, 16 DAgger rounds | 11.38 ± 4.08 / 11.20 ± 3.95 | 50.0 s / 50.7 s | 52 of 100 | `runs_v1/clone_rbf_sym_pool4_dagger16` |
| E43 | PPO on E42, same settings as E25 | 10.96 ± 3.93 / 10.52 ± 3.75 | 50.6 s / 48.8 s | 48 of 100 | `runs_v1/ppo_ego_rbf_sym_pool4_seed0` |
| E44 | PPO on E42, lr 5e-5 instead of 1e-5 | 7.52 ± 4.60 / 8.12 ± 4.06 | 41.3 s / 41.3 s | 29 of 100 | `runs_v1/ppo_ego_rbf_sym_pool4_lr5e-05_seed0` |
| E45 | PPO on E42, lr 1e-4 | 5.88 ± 3.87 / 5.66 ± 3.76 | 32.8 s / 27.4 s | 9 of 100 | `runs_v1/ppo_ego_rbf_sym_pool4_lr0.0001_seed0` |

50 episodes per protocol. Against E24 / E25 (5.85 / 5.00 and 6.26 / 6.08 food): about 50% more food.
DAgger: disagreement fell from 0.212 in round 1 to 0.154 in round 8 (E24 stayed at 0.21 to 0.25). Food in the rounds rose from 3.05 to 9.55.
E40: rounds 1 to 8 repeat E31 exactly (same seeds). Food in the rounds: 9.61, 9.45, 9.85, 10.39, 10.41, 10.21, 10.60, 10.49 for rounds 9 to 16, disagreement 0.145 to 0.125. The gain flattens after round 12.
E41: food in round 8 9.38 (E31: 9.55), disagreement 0.151 (E31: 0.154). On the held-out episodes 10.1 against 8.7. Unlike E23, pooling 4x4 with symmetry does not memorize: validation accuracy 0.95, the same as E31.
Log of both runs: `runs_v1/solve_run.log`.
E42: food in round 16 11.67, disagreement 0.116. Diagnosis on 60 other seeds: 11.62 food, disagreement 0.111 (E31: 0.139). Food inside the local view 0.068, outside 0.125. Snake length over 105: 0.145 (56% of steps). 30 deaths, 26 into the body at mean length 228. The policy agreed with the expert for all of the last 30 steps before 46% of the body deaths, so the expert would have made the same moves.
E43: PPO did not improve on E42. Approximate KL per update 0.0004 to 0.0007, so lr 1e-5 barely moves the policy. Training food (sampled actions) 5.7 to 6.7 against 11.4 for E42 with argmax actions on the held-out episodes. PPO optimizes the sampled policy, which eats about half as much.
Log: `runs_v1/combined_run.log`.
E44, E45: larger steps make PPO worse. Training food fell from 6.8 to 3.3 (lr 5e-5) and from 6.6 to 2.2 (lr 1e-4) over 3M steps, with approximate KL 0.002 and 0.003 per update. At lr 1e-5 (E43) the policy barely moves, above it PPO degrades it. Log: `runs_v1/lr_run.log`.
Diagnosis of E31 on 60 other seeds: 9.65 food, disagreement 0.139 (E24: 0.218). Food inside the local view 0.034, outside 0.169. Snake length over 105: 0.185 (E24: 0.302). 26 deaths, 20 of them into the body at mean length 170.

## Perception pretraining (required baseline)

| ID | Method | Result | Files |
|---|---|---|---|
| E33 | Perception network: frame-stack encoder on RBF, 4 frames, 5 label heads, 5k steps | Did not learn. Val direction accuracy stayed at 0.402 (the majority class) and head error at 19 cells from step 500 on. Test: speed and acceleration errors equal to predicting the mean, collision recall 0 for every collision kind | `runs_v1/night/perception_rbf` |
| E34 | Frame-stack PPO on RBF, 3M steps, from scratch | 0.00 / 0.00 food, 8.2 s / 5.5 s | `runs_v1/night/ppo_rbf_seed0` |
| E35 | Same as E34, encoder from E33 | 0.00 / 0.00 food, 6.3 s / 5.6 s | `runs_v1/night/ppo_rbf_perception_seed0` |

Diagnosis of E33, 500 steps each, test split, same labels and loss (smooth L1 for speed and acceleration, head error scaled by 10):

| ID | Encoder | Live units | Head error | Direction accuracy | Speed error | Accel error | Collision recall (wall / body / boundary) |
|---|---|---|---|---|---|---|---|
| Trivial | Mean or majority class | | 16.3 cells | 0.358 | 2.01 cells/s | 1.89 cells/s² | 0 / 0 / 0 |
| E36 | Frame stack, 4 frames | 0.23 | 17.2 cells | 0.358 | 1.97 | 1.18 | 0 / 0 / 0 |
| E37 | Ego-centered, single frame | 0.33 | 4.1 cells | 0.905 | 1.52 | 1.28 | 0 / 0 / 0.92 |

The frame-stack encoder is alive (23% of the features fire) and still predicts constants. The loss change made no difference. The ego-centered encoder learns head and direction within 500 steps. The head is one white pixel in 80x80, and plain CNNs are known to fail at mapping a single pixel to its coordinates (CoordConv, Liu et al., NeurIPS 2018). The ego-centered network finds the head by construction. This is also a likely reason why frame-stack PPO never learned (E04, E34). E35 started from an encoder that predicts constants and says nothing about pretraining.

| ID | Method | Result | Files |
|---|---|---|---|
| E38 | Ego-centered perception network, 5k steps | Test: head 2.9 cells (mean 16.3), direction 0.924 (majority 0.358), speed 1.32 cells/s (mean 2.01), acceleration 1.24 cells/s² (mean 1.89), collision recall wall 0.71, body 0.00, boundary 0.92, none 0.99. 37% live units | `runs_v1/perception_ego_rbf` |
| E39 | Ego-centered PPO from scratch, starting from the E38 features, same settings as E22 | Food 0.04 / 0.02. Survival 57.0 s / 46.4 s. 82 of 100 reach the time limit. Training food at or below 0.06 for all 3M steps | `runs_v1/ppo_ego_rbf_scratch_perception_seed0` |

E39 against E22 (same network and settings, random start): food unchanged (0.00 / 0.02), survival longer (45.9 s / 28.4 s, 42 of 100 at the time limit). Perception pretraining helps the agent stay alive and does not make it eat. Body collisions within 3 steps are never predicted (206 training rows).
Log: `runs_v1/perception_run.log`.

Acceleration: smooth L1 predicts the median, so its error is below the error of the mean without learning (E36). Only the frame-stack run is affected.

## World model per cell move

Data D3 (`collect_cells.py`): 200 / 30 / 30 episodes (seeds 70000+, 71000+, 72000+), played by E42 with a random direction held for one cell move with probability 0, 0.05 or 0.1 (cycled over episodes). One row per cell move. Train: 109,510 rows, 1,452 food, 141 deaths, snake length up to 397. No move skipped a cell. Without noise E42 eats 11.2 per episode with 0.4 deaths per episode. With 0.05 and 0.1 noise: 5.9 and 4.5 food, 0.9 and 0.8 deaths. The expert's choice matches the next move in 91% of rows.
Second version of D3 adds, for each row and each of the four directions, whether moving there next ends the game (from the simulator state). Checked on 12 episodes: the label of the taken move equals the actual outcome in all 2,838 transitions.

Spatial model (`cell_world_model.py`): 20x20x64 latent map, ConvGRU dynamics, 8 moves with frames then 8 open-loop, 20k steps. Planning (`plan_agent.py`): tree search 4 moves deep, E42 as the prior. Food default / random start, 50 episodes.

| ID | Objective | Val at 20k steps (context / open loop) | Planning | Food | Survival |
|---|---|---|---|---|---|
| E46 | JEPA (SIGReg) | Death recall 0.08 / 0.17, precision 0.33 / 0.49. Policy accuracy 0.56 / 0.58 (0.76 / 0.83 at 5k steps). Food recall 0.08 / 0.02 | Search alone | 0.00 / 0.00 | 12.1 s / 6.5 s |
| E47 | Same model as E46 | | Search overrides E42 above a margin of 0.1 | 0.42 / 0.24 | 16.9 s / 9.1 s |
| E48 | Reconstruction | Death recall 0.21 / 0.26, precision 0.46 / 0.49. Policy accuracy 0.58 / 0.59 (0.60 / 0.74 at 5k). Food recall 0.55 / 0.34. Head pixel 0.99 | Search overrides E42 above a margin of 0.1 | 0.66 / 0.28 | 10.4 s / 11.6 s |

E42 alone: 11.38 / 11.20. The search changed the move of E42 in 27% to 65% of the cell moves and made it far worse. Two causes in the logs: the training losses keep falling while validation policy accuracy falls from 0.83 to 0.58 (200 training mazes, no symmetry augmentation), and death recall never passes 0.3 although the label only depends on the cells next to the head. The heads read the whole 20x20 map, like the frame-stack encoder that could not find the head (E36). Files: `runs_v1/cell_world_model`.
Next version (`latent_world_model.py`): vector latent from the ego-centered encoder, MLP dynamics, same heads, symmetry augmentation.

Latent model (`latent_world_model.py`), 10k steps, encoder initialized from E42. Val: death recall 0.98 on the real frame, 0.86 one move ahead, 0.79 eight moves ahead (precision 0.99 / 0.96 / 0.81). Food recall on imagined moves 0.85. Policy accuracy 0.91 / 0.89 / 0.84. Value error 0.23 to 0.28. Latent error one move ahead 0.29 against 0.44 for copying the current latent, eight moves ahead 0.50 against 1.50. Validation did not get worse during training.

| ID | Planning (`plan_latent.py`), depth 6 | Food | Survival | Deaths body / wall / boundary | Moves changed |
|---|---|---|---|---|---|
| E42 | Cloned policy alone | 11.38 / 11.20 | 50.0 s / 50.7 s | 38 / 10 / 0 | |
| E49 | Search overrides E42 above a margin of 0.1 | 6.78 / 6.28 | 48.5 s / 46.0 s | 43 / 13 / 1 | 3,812 of 55,129 |
| E50 | Search alone | 1.20 / 0.94 | 42.6 s / 35.6 s | 54 / 4 / 2 | 9,612 of 21,918 |
| E51 | Survival-only search (ignores food and value), margin 0.3 | 11.54 / 11.28 | 51.4 s / 50.9 s | 43 / 6 / 0 | printed in the terminal, not saved |

The model predicts death and food on held-out data, and planning with it still lowers the score. E50 survives and barely eats: beyond 6 moves the food is only visible through the value head, whose error (0.23) is larger than the margin. In E49 the search changes 7% of the moves and body deaths do not fall. Files: `runs_v1/latent_world_model`.

E51: same food as E42 within noise, and body deaths do not fall (43 against 38). Avoiding the deaths the model can see 6 moves ahead does not remove the traps.

Seed 1, same settings as seed 0: frame-stack PPO raw RGB 0.00 / 0.00, frame-stack PPO RBF 0.00 / 0.02, ego-centered PPO from scratch 0.04 / 0.04 (survival 58.1 s / 32.7 s), perception then PPO 0.06 / 0.02 (survival 58.9 s / 47.5 s). Perception network seed 1: head error 3.4 cells, direction accuracy 0.926. Cloning with symmetry, 4x4 far view, 16 DAgger rounds, seed 1: 10.88 ± 3.77 / 11.38 ± 4.03, survival 49.6 s / 51.8 s (seed 0, E42: 11.38 / 11.20). Log: `runs_v1/seed1/night2_run.log`.

Seed 2 and the rest of seed 1 (`seed2_run.log`), same settings as seed 0: PPO on the cloned policy seed 1 9.80 ± 4.58 / 10.12 ± 4.43 (cloned policy seed 1: 10.88 / 11.38). Seed 2: frame-stack PPO raw RGB 0.00 / 0.00, frame-stack PPO RBF 0.00 / 0.00, ego-centered PPO from scratch 0.02 / 0.04, perception then PPO 0.00 / 0.02, cloning with 16 DAgger rounds 11.70 ± 3.72 / 10.50 ± 3.60.

## Final results across training seeds

Snapshot of 2026-12-10, before further code changes. 50 held-out episodes per protocol, default / random start. Copies of all result files, logs, cloned policies, perception encoders and PPO models: `runs_v1/final_snapshot`.

| Method | Seed | Food | Return | Survival (s) | Reaching 60 s |
|---|---|---|---|---|---|
| Random actions | | 0.00 / 0.00 | -1.00 / -1.00 | 1.0 / 0.8 | 0 of 100 |
| Frame-stack PPO, raw RGB | 1 | 0.00 / 0.00 | -1.00 / -1.00 | 7.0 / 4.0 | 0 |
| Frame-stack PPO, raw RGB | 2 | 0.00 / 0.00 | -1.00 / -1.00 | 6.8 / 5.4 | 0 |
| Frame-stack PPO, RBF | 0 | 0.00 / 0.00 | -1.00 / -1.00 | 8.2 / 5.5 | 0 |
| Frame-stack PPO, RBF | 1 | 0.00 / 0.02 | -1.00 / -0.98 | 7.7 / 5.8 | 0 |
| Frame-stack PPO, RBF | 2 | 0.00 / 0.00 | -1.00 / -1.00 | 6.3 / 5.1 | 0 |
| Ego PPO from scratch, raw RGB | 0 | 0.00 / 0.02 | -0.02 / -0.24 | 58.9 / 48.9 | 86 |
| Ego PPO from scratch, RBF | 0 | 0.00 / 0.02 | -0.40 / -0.74 | 45.9 / 28.4 | 42 |
| Ego PPO from scratch, RBF | 1 | 0.04 / 0.04 | -0.02 / -0.58 | 58.1 / 32.7 | 66 |
| Ego PPO from scratch, RBF | 2 | 0.02 / 0.04 | -0.28 / -0.36 | 46.6 / 41.8 | 65 |
| Ego perception, then PPO | 0 | 0.04 / 0.02 | -0.02 / -0.28 | 57.0 / 46.4 | 82 |
| Ego perception, then PPO | 1 | 0.06 / 0.02 | 0.04 / -0.34 | 58.9 / 47.5 | 81 |
| Ego perception, then PPO | 2 | 0.00 / 0.02 | -0.02 / -0.32 | 58.9 / 45.1 | 82 |
| Cloning + DAgger (E42 settings) | 0 | 11.38 ± 4.08 / 11.20 ± 3.95 | 10.88 / 10.74 | 50.0 / 50.7 | 52 |
| Cloning + DAgger | 1 | 10.88 ± 3.77 / 11.38 ± 4.03 | 10.36 / 10.96 | 49.6 / 51.8 | 53 |
| Cloning + DAgger | 2 | 11.70 ± 3.72 / 10.50 ± 3.60 | 11.40 / 10.16 | 55.0 / 53.2 | 68 |
| Cloning, then PPO at 60 Hz (lr 1e-5) | 0 | 10.96 ± 3.93 / 10.52 ± 3.75 | 10.48 / 9.96 | 50.6 / 48.8 | 48 |
| Cloning, then PPO at 60 Hz | 1 | 9.80 ± 4.58 / 10.12 ± 4.43 | 9.18 / 9.56 | 45.3 / 47.7 | 41 |
| Cloning, then PPO at 60 Hz | 2 | 10.00 ± 4.11 / 10.26 ± 4.16 | 9.46 / 9.80 | 50.7 / 52.2 | 50 |

Cloned policy over the three seeds: 11.32 ± 0.41 / 11.03 ± 0.46 food (mean and standard deviation over seeds). PPO at 60 Hz on top, mean over the three seeds: 10.25 / 10.30. It ends below its cloned policy in every seed.
Note (2026-12-10): `eval_expert.py` was not yet committed when this entry was logged. It is committed separately with the cell-move PPO work.
Scripted expert on the same 50 held-out seeds (`eval_expert.py`, `results/expert.csv`): 18.30 ± 5.16 / 18.44 ± 4.68 food, return 18.00 / 18.04, survival 55.9 s / 55.6 s, 65 of 100 reach 60 s, 33 body and 2 wall collisions. This replaces the 17.8 from the 12-seed test. The cloned policy reaches 61% of it.
Learning curves for the report: `report/curves.png`, drawn by `report/fig.py` from `report/curves.json` (binned from the monitor files).
Reloading a saved policy: `play.py <run>` evaluates it on the held-out seeds, `play.py <run> --gif <maze seed>` saves an episode to `videos/`. Add `--folder runs_v1/final_snapshot` for the archived copies.
Perception network (ego-centered, test split), seeds 0 / 1 / 2: head error 2.9 / 3.4 / 3.1 cells, direction accuracy 0.924 / 0.926 / 0.925. Seed 2 collision recall: wall 0.79, body 0.00, boundary 0.83.
Not run: `finetune_ppo.py --sharpen` (the flag exists, one stopped attempt of 16k steps in `sharp_run.log`).
Still missing for the project specification: frame-stack PPO raw RGB seed 0 at 3M steps, collision precision per class, learning curves, expert on the 50 held-out seeds, time of perception pretraining.

## Design choices and the experiments behind them

| Choice | Evidence | Caveat |
|---|---|---|
| Imitation before PPO | E04, E21, E22, E27: PPO from scratch eats almost nothing after 21.5M and 3M steps, at 60 Hz and with action repeat 4. E16: 5.0 food | E29, E30: shaping scaled by 4 and 16 does not help. One seed |
| DAgger after cloning | E14 to E16: 2.0 to 5.0 food | Label change between E15 and E16 |
| Hold-direction labels | Press-once labels are 70% "no input". Holding plays like the expert (17.8 food in both cases) | E11 vs E13 still both 0 food |
| Ego-centered policy input | E13 vs E14: same labels, 0.00 vs 2.00 food | Network also differs |
| Spatial latent for the world model | E05, E06 vs E07, E08: head and food 0.00 vs 0.4 to 0.8 | |
| More and shorter episodes (D2) | E07 vs E09: validation loss 387 to 197, food 0.61 to 0.87 | Reward weights added at the same time |
| Reconstruction vs JEPA | E09 vs E10: reconstruction keeps head and food better, JEPA reads direction better | One seed, 10k steps, JEPA still improving |
| RBF vs raw RGB | E19 vs E20 and E16 vs E17: RBF ahead on food and survival | One seed. E17 has 20 episodes |
| Larger batches, shaped reward, lower lr for PPO | E18 vs E19: 3.88 vs 5.58 food | Three changes at once |
| Pixel loss weights | Without them the loss stayed at the all-background value for 300 steps. With them it left that value at step 900 | Not run to the same length without weights |
| Symmetry augmentation in cloning | E31 vs E24 and E32 vs E25: about 50% more food, disagreement 0.139 vs 0.218 | One seed |
| Pooled far view | E23 vs E14: the full-detail far view memorizes the training mazes, validation accuracy 0.64 vs 0.93 | |
| Longer DAgger episodes | E16 vs E24: 5.02 / 4.48 to 5.85 / 5.00 food | 6 vs 8 rounds, E24 has 20 episodes |
| Staying at 60 Hz | E22 vs E27 and E25 vs E28: action repeat 4 gives no gain from scratch (0.02 vs 0.06 food) and costs food after imitation (6.1 to 6.3 vs 4.6 to 4.9) | One seed |
| SIGReg instead of VICReg | Not compared. VICReg only ran a 300-step smoke test | |

## To run

- [ ] Frame-stack PPO raw RGB seed 0 at 3M steps, to match the budget of the other PPO runs
Priority (2026-12-03): close the gap to the expert first, world models after. Seeds wait until the main agent is final.

- [ ] Optional: PPO with a penalty for drifting from the cloned policy
- [ ] World model per cell move (JEPA encoder with SIGReg, ConvGRU dynamics, reward, continue and value heads), planning with E42 as the prior. Data: `collect_cells.py`
- [ ] Expert on the 50 held-out seeds with `evaluate()`
- [ ] Collision precision next to recall in the perception metrics (the project PDF asks for both)
- [ ] Expert reference with `evaluate()` on the 50 held-out seeds, saved to `results/`
- [ ] E17 on 50 episodes
- [ ] World models on the test split, with a stricter open-loop measure
- [ ] PPO on imagined rollouts (time-boxed)
- [ ] Learning curves, demo clips, final rollout figure
- [ ] Seeds for the final methods (3M steps each, seeds 0 to 2): frame-stack PPO raw RGB and RBF, ego-centered PPO from scratch, perception then PPO, cloning with symmetry then PPO. Frame-stack raw RGB seed 0 is rerun at 3M so all PPO runs share one budget. The 21.5M run is kept in `runs_v1/ppo_raw_seed0_21M`

## Cell-move PPO and Phase 1-2 updates (2026-12-10, branch `improvements`)

50 held-out episodes per protocol (seeds 10000 to 10049), default / random start, 60 Hz physics.

| ID | Method | Setup | Food | Return | Survival (s) | Timeouts | Deaths (body / wall / boundary) | Files |
|---|---|---|---|---|---|---|---|---|
| E52 | Frame-stack PPO, raw RGB, seed 0 | 3M steps at 60 Hz, 31.3 min (matches 3M budget of seeds 1 and 2) | 0.02 ± 0.14 / 0.00 ± 0.00 | -0.98 / -1.00 | 6.3 / 5.5 | 0 of 100 | 0 / 34 / 66 | `runs/ppo_raw_seed0`, `results/ppo_raw_seed0.csv` |
| E53 | Cell-move KL-anchored PPO on E42, seed 0 (`cell_ppo.py`) | 500k cell moves (~3M env steps), 36.2 min, gamma 0.985, gae_lambda 0.95, lr 5e-5, kl_coef 0.05, warmup 40k, env reward only (no Manhattan shaping) | 12.24 ± 3.64 / 11.58 ± 3.40 | 11.76 / 11.20 | 52.2 / 53.2 | 57 of 100 | 25 / 15 / 3 | `runs/cell_ppo_ego_rbf_sym_pool4_seed0`, `results/cell_ppo_ego_rbf_sym_pool4_seed0.csv` |
| E54 | Cell-move PPO from scratch, ego RBF, seed 0 (`cell_ppo.py`) | 500k cell moves, 24.8 min, pool 4, cell-move shaping scale 2.0, lr 2.5e-4 | 0.02 ± 0.14 / 0.06 ± 0.24 | -0.02 / -0.08 | 57.9 / 53.3 | 91 of 100 | 3 / 2 / 4 | `runs/cell_ppo_ego_rbf_scratch_pool4_shaping2_seed0`, `results/cell_ppo_ego_rbf_scratch_pool4_shaping2_seed0.csv` |
| E55 | Temporal ego perception (`perception.py --ego --stack 4 --prepool`), seed 0 | 4 head-aligned frames, learned pre-pool color projection, 5k steps, 27.7 min | Test: head 2.97 cells, direction 0.925, speed 1.31 cells/s, accel 1.24 cells/s^2 | | | | Recall / precision: none 0.989 / 1.000, wall 0.857 / 0.099, body 0.000 / 0.000, boundary 1.000 / 0.261 | `runs/perception_ego_rbf_stack4_prepool` |
| E56 | Cloning check with pre-pool color projection (`clone.py --prepool`), seed 0 | 2 DAgger rounds, 20 held-out episodes | 5.95 ± 3.29 / 5.50 ± 3.28 | 5.35 / 4.80 | 40.3 / 38.7 | 14 of 40 | 10 / 15 / 1 | `runs/clone_rbf_sym_pool4_prepool` |

Notes on E52 to E56:
- E52 completes the 3-seed frame-stack raw RGB baseline at 3M steps.
- E53 (seed 0) is above the cloned E42 policy on this seed. Over three seeds it is not (see the notes on E57 to E61 and the corrections below). E53 is the first PPO run to end above the cloned E42 policy on a single seed (12.24 / 11.58 vs 11.38 / 11.20 for E42 and 10.96 / 10.52 for 60 Hz PPO E43), reducing body deaths from 38 to 25 and raising timeouts from 52 to 57 of 100. Sampled training food reached 7.7 to 8.5 against ~5.7 for 60 Hz PPO.
- E54 confirms that even at the cell-move decision rate with shaping, PPO from scratch converges to the survival local optimum (91 of 100 episodes reach 60 s without eating).
- E55 raises wall collision recall from 0.71 to 0.857 and boundary recall from 0.92 to 1.000, and adds per-class precision and pretraining time (27.7 min). Speed and acceleration errors change little because 4 consecutive 60 Hz frames span 0.067 s, which is shorter than one cell move at normal speeds.
- E56 trailed E42 at DAgger round 1 (2.66 food, 0.269 disagreement vs 3.05 and 0.212), so a full 16-round pre-pool run was skipped.

## Phase 3 and Phase 4 updates (2026-12-10, branch `improvements`)

50 held-out episodes per protocol (seeds 10000 to 10049), default / random start, 60 Hz physics.

| ID | Method | Setup | Food | Return | Survival (s) | Timeouts | Deaths (body / wall / boundary) | Files |
|---|---|---|---|---|---|---|---|---|
| E57 | Prior-weighted latent WM search (`plan_latent.py`) | Existing `latent_world_model`, depth 6, margin 0.1, prior_weight 0.3 | 9.68 ± 4.60 / 9.30 ± 3.34 | 9.22 / 8.68 | 47.1 / 47.6 | 46 of 100 | 30 / 20 / 4 | `results/plan_latent_world_model_depth6_margin0.1_pw0.3.csv` |
| E58 | Prior-weighted latent WM search (`plan_latent.py`) | Existing `latent_world_model`, depth 6, margin 0.1, prior_weight 0.6 | 9.08 ± 4.44 / 9.18 ± 3.92 | 8.48 / 8.62 | 43.4 / 45.7 | 42 of 100 | 32 / 20 / 6 | `results/plan_latent_world_model_depth6_margin0.1_pw0.6.csv` |
| E59 | Clean-value latent WM + prior-weighted search | `latent_world_model.py --clean-value` (10k steps, value on noise=0 only), depth 6, margin 0.1, prior_weight 0.3 | 9.30 ± 4.34 / 9.20 ± 4.40 | 8.70 / 8.72 | 47.5 / 45.9 | 46 of 100 | 37 / 17 / 0 | `runs/latent_world_model_cleanval`, `results/plan_latent_world_model_cleanval_depth6_margin0.1_pw0.3.csv` |
| E60 | Cell-move KL-anchored PPO on cloned seed 1 (`cell_ppo.py`) | Same settings as E53, 500k cell moves, 36.9 min | 9.96 ± 4.24 / 9.96 ± 3.97 | 9.40 / 9.36 | 46.1 / 46.2 | 42 of 100 | 39 / 18 / 1 | `runs/cell_ppo_ego_rbf_sym_pool4_seed1`, `results/cell_ppo_ego_rbf_sym_pool4_seed1.csv` |
| E61 | Cell-move KL-anchored PPO on cloned seed 2 (`cell_ppo.py`) | Same settings as E53, 500k cell moves, 36.6 min | 10.68 ± 3.31 / 11.38 ± 3.65 | 10.04 / 10.98 | 48.5 / 53.1 | 48 of 100 | 37 / 11 / 4 | `runs/cell_ppo_ego_rbf_sym_pool4_seed2`, `results/cell_ppo_ego_rbf_sym_pool4_seed2.csv` |

Notes on E57 to E61:
- E57 to E59: Adding KL prior regularization to tree search recovers ~3 food over unconstrained search (9.68 / 9.30 vs 6.78 / 6.28 in E49) and cuts body deaths from 43 to 30, though 6-move latent rollouts still trail E42 alone (11.38 / 11.20).
- E53, E60, E61 (3 seeds of cell-move KL-PPO): Mean across seeds is 10.96 ± 0.95 / 10.97 ± 0.72 food (return 10.40 / 10.51, survival 48.9 s / 50.8 s) in ~36.6 min per seed, against 10.25 ± 0.51 / 10.30 ± 0.17 for 60 Hz PPO (145 min per seed) and 11.32 ± 0.34 / 11.03 ± 0.38 for the cloned policies. Cell-move KL-PPO beats 60 Hz PPO across seeds (+0.71 / +0.67 food, 4x faster), beats the cloned policy on seed 0 default and random (12.24 / 11.58 vs 11.38 / 11.20) and seed 2 random (11.38 vs 10.50), and matches the cloned 3-seed random-start mean within noise.

## Corrections and three-seed reading of E53 to E61 (2026-12-10)

- Cell-move PPO on the cloned policy, three seeds (E53, E60, E61): 10.96 ± 1.17 / 10.97 ± 0.88 food. Cloned policy: 11.32 ± 0.41 / 11.03 ± 0.46. 60 Hz PPO: 10.25 ± 0.62 / 10.30 ± 0.20. Standard deviations over seeds with n − 1 (the summary table in `report/new_results.md` divides by n, which gives 1.17 → 0.95, 0.41 → 0.34).
- Per seed against the cloned policy: seed 0 +0.86 / +0.38, seed 1 −0.92 / −1.42, seed 2 −1.02 / +0.88. Cell-move PPO keeps the cloned policy's level and does not raise it on average. The training curve is flat after the first 30k moves.
- Against 60 Hz PPO it is higher in 5 of 6 seed and protocol pairs (seed 1 random start is lower, 9.96 against 10.12), at about a quarter of the training time (36 to 37 min against 117 to 146 min).
- Effective GAE horizon of cell-move PPO: 1 / (1 − 0.985 × 0.95) ≈ 15 cell moves.
- E56: the matching baseline is the 4x4-pooled cloning run (E41), which had 3.34 food and 0.202 disagreement in DAgger round 1 and 5.21 and 0.203 in round 2. E56 had 4.89 and 0.202 in round 2, so the pre-pool projection is about equal, not worse.
- Running at the time of writing (`run_overnight.sh`): cell-move PPO for 1.5M moves (kl 0.02, lr 3e-5) on seed 0, then cloning with a space-aware teacher (`safe_teacher.py`) and cell-move PPO on it.
- Report: `report/report.docx`, `.tex` and `.pdf` contain all results up to E61. `report/report_additions.md` (other agent) is superseded by them.

## Overnight runs: 1.5M cell-move PPO and SafeTeacher pipeline (2026-12-10, branch `improvements`)

50 held-out episodes per protocol (seeds 10000 to 10049), default / random start, 60 Hz physics. Log: `overnight_run.log`.

| ID | Method | Setup | Food | Return | Survival (s) | Timeouts | Deaths (body / wall / boundary) | Files |
|---|---|---|---|---|---|---|---|---|
| E62 | Space-aware scripted expert (`safe_teacher.py`) | Flood-fill + virtual-snake tail-reachability safety check + straight-line BFS tie-breaking (CPU, 251.1 s) | 18.26 ± 4.46 / 18.68 ± 3.83 | 18.14 / 18.58 | 57.9 / 59.5 | 89 of 100 | 11 / 0 / 0 | `results/safe_expert.csv` |
| E63 | Longer cell-move KL-PPO on E42, seed 0 (`cell_ppo.py`) | 1.5M cell moves, 111.6 min, kl_coef 0.02, lr 3e-5, warmup 40k, env reward only | 11.20 ± 3.45 / 11.30 ± 3.69 | 10.82 / 10.90 | 52.3 / 52.3 | 61 of 100 | 28 / 8 / 3 | `runs/cell_ppo_ego_rbf_sym_pool4_kl0.02_lr3e-05_1500k_seed0`, `results/cell_ppo_ego_rbf_sym_pool4_kl0.02_lr3e-05_1500k_seed0.csv` |
| E64 | Cloning + 16 DAgger on `SafeTeacher` (`clone.py --safe-teacher`), seed 0 | Symmetry, pool 4, 16 DAgger rounds (1,215,016 frames total) | 11.38 ± 3.55 / 10.48 ± 3.74 | 10.94 / 10.06 | 52.9 / 50.5 | 57 of 100 | 35 / 5 / 3 | `runs/clone_rbf_sym_pool4_safe`, `results/clone_rbf_sym_pool4_safe.csv` |
| E65 | Cell-move KL-PPO on `SafeTeacher` clone (`cell_ppo.py --safe-teacher`), seed 0 | 500k cell moves, 36.7 min, kl_coef 0.05, lr 5e-5, warmup 40k, env reward only | 11.68 ± 3.34 / 11.90 ± 3.32 | 11.28 / 11.48 | 53.0 / 52.4 | 59 of 100 | 34 / 7 / 0 | `runs/cell_ppo_ego_rbf_sym_pool4_safe_seed0`, `results/cell_ppo_ego_rbf_sym_pool4_safe_seed0.csv` |

Notes on E62 to E65:
- E62 (`SafeTeacher`) cuts expert deaths from 35 of 100 (33 body, 2 wall) down to 11 of 100 (11 body, 0 wall) and raises 60 s timeouts from 65 to 89 of 100.
- E63 confirms that running cell-move KL-PPO 3x longer with a looser KL penalty (0.02) improves survival (61 of 100 timeouts, 39 total deaths vs 48 in E42) without exceeding the 500k kl=0.05 seed-0 food peak (12.24 / 11.58).
- E64 and E65 show that `SafeTeacher` cloning plateaus at 11.38 / 10.48 with the shallow 3-layer `EgoPolicy` (4x4 far-view pooling), and cell-move KL-PPO on top lifts it by +0.30 / +1.42 food to 11.68 / 11.90 (highest random-start score so far, 0 boundary deaths).

## EgoResNet (pool=2, SafeTeacher) overnight breakthrough (2026-12-11, branch `improvements`)

50 held-out episodes per protocol (seeds 10000 to 10049), default / random start, 60 Hz physics. Log: `overnight_resnet.log`.

| ID | Method | Setup | Food | Return | Survival (s) | Timeouts | Deaths (body / wall / boundary) | Files |
|---|---|---|---|---|---|---|---|---|
| E66 | EgoResNet cloning + 16 DAgger on `SafeTeacher` (`clone.py --arch resnet --pool 2 --safe-teacher`), seed 0 | GroupNorm ResBlocks, 1x1 conv bottlenecks, 512-dim trunk (3.61M params), symmetry, pool 2, AdamW + cosine LR, 6k base + 16x3k steps (1,532,406 frames, final disagreement 0.069) | 14.56 ± 3.21 / 13.12 ± 3.79 | 14.20 / 12.76 | 55.4 / 52.6 | 64 of 100 | 34 / 0 / 2 | `runs/clone_rbf_sym_pool2_resnet_safe`, `results/clone_rbf_sym_pool2_resnet_safe.csv` |
| E67 | Cell-move KL-PPO on EgoResNet `SafeTeacher` clone (`cell_ppo.py --arch resnet --pool 2 --safe-teacher`), seed 0 | 500k cell moves, 168.4 min, kl_coef 0.05, lr 5e-5, warmup 40k, env reward only | 13.36 ± 3.19 / 14.18 ± 3.56 | 12.76 / 13.94 | 51.7 / 55.9 | 58 of 100 | 40 / 2 / 0 | `runs/cell_ppo_ego_rbf_sym_pool2_resnet_safe_seed0`, `results/cell_ppo_ego_rbf_sym_pool2_resnet_safe_seed0.csv` |

Notes on E66 and E67:
- E66 sets the highest default-start food score in the project (14.56 ± 3.21, 80% of the scripted BFS expert, +3.18 food over E42) with zero wall collisions across all 100 held-out episodes and 64 of 100 timeouts.
- E67 sets the highest random-start food score in the project (14.18 ± 3.56, +1.06 over E66 and +2.98 over E42), with 38 of 50 random-start episodes reaching 60 s and zero wall or boundary collisions on random starts.

## EgoResNet (pool=2, SafeTeacher) overnight breakthrough (2026-12-11, branch `improvements`)

50 held-out episodes per protocol (seeds 10000 to 10049), default / random start, 60 Hz physics. Log: `overnight_resnet.log`.

| ID | Method | Setup | Food | Return | Survival (s) | Timeouts | Deaths (body / wall / boundary) | Files |
|---|---|---|---|---|---|---|---|---|
| E66 | EgoResNet cloning + 16 DAgger on `SafeTeacher` (`clone.py --arch resnet --pool 2 --safe-teacher`), seed 0 | GroupNorm ResBlocks, 1x1 conv bottlenecks, 512-dim trunk (3.61M params), symmetry, pool 2, AdamW + cosine LR, 6k base + 16x3k steps (1,532,406 frames, final disagreement 0.069) | 14.56 ± 3.21 / 13.12 ± 3.79 | 14.20 / 12.76 | 55.4 / 52.6 | 64 of 100 | 34 / 0 / 2 | `runs/clone_rbf_sym_pool2_resnet_safe`, `results/clone_rbf_sym_pool2_resnet_safe.csv` |
| E67 | Cell-move KL-PPO on EgoResNet `SafeTeacher` clone (`cell_ppo.py --arch resnet --pool 2 --safe-teacher`), seed 0 | 500k cell moves, 168.4 min, kl_coef 0.05, lr 5e-5, warmup 40k, env reward only | 13.36 ± 3.19 / 14.18 ± 3.56 | 12.76 / 13.94 | 51.7 / 55.9 | 58 of 100 | 40 / 2 / 0 | `runs/cell_ppo_ego_rbf_sym_pool2_resnet_safe_seed0`, `results/cell_ppo_ego_rbf_sym_pool2_resnet_safe_seed0.csv` |

Notes on E66 and E67:
- E66 sets the highest default-start food score in the project (14.56 ± 3.21, 80% of the scripted BFS expert, +3.18 food over E42) with zero wall collisions across all 100 held-out episodes and 64 of 100 timeouts.
- E67 sets the highest random-start food score in the project (14.18 ± 3.56, +1.06 over E66 and +2.98 over E42), with 38 of 50 random-start episodes reaching 60 s and zero wall or boundary collisions on random starts.

## Overnight runs: 1.5M cell-move PPO and SafeTeacher pipeline (2026-12-10, branch `improvements`)

50 held-out episodes per protocol (seeds 10000 to 10049), default / random start, 60 Hz physics. Log: `overnight_run.log`.

| ID | Method | Setup | Food | Return | Survival (s) | Timeouts | Deaths (body / wall / boundary) | Files |
|---|---|---|---|---|---|---|---|---|
| E62 | Space-aware scripted expert (`safe_teacher.py`) | Flood-fill + virtual-snake tail-reachability safety check + straight-line BFS tie-breaking (CPU, 251.1 s) | 18.26 ± 4.46 / 18.68 ± 3.83 | 18.14 / 18.58 | 57.9 / 59.5 | 89 of 100 | 11 / 0 / 0 | `results/safe_expert.csv` |
| E63 | Longer cell-move KL-PPO on E42, seed 0 (`cell_ppo.py`) | 1.5M cell moves, 111.6 min, kl_coef 0.02, lr 3e-5, warmup 40k, env reward only | 11.20 ± 3.45 / 11.30 ± 3.69 | 10.82 / 10.90 | 52.3 / 52.3 | 61 of 100 | 28 / 8 / 3 | `runs/cell_ppo_ego_rbf_sym_pool4_kl0.02_lr3e-05_1500k_seed0`, `results/cell_ppo_ego_rbf_sym_pool4_kl0.02_lr3e-05_1500k_seed0.csv` |
| E64 | Cloning + 16 DAgger on `SafeTeacher` (`clone.py --safe-teacher`), seed 0 | Symmetry, pool 4, 16 DAgger rounds (1,215,016 frames total) | 11.38 ± 3.55 / 10.48 ± 3.74 | 10.94 / 10.06 | 52.9 / 50.5 | 57 of 100 | 35 / 5 / 3 | `runs/clone_rbf_sym_pool4_safe`, `results/clone_rbf_sym_pool4_safe.csv` |
| E65 | Cell-move KL-PPO on `SafeTeacher` clone (`cell_ppo.py --safe-teacher`), seed 0 | 500k cell moves, 36.7 min, kl_coef 0.05, lr 5e-5, warmup 40k, env reward only | 11.68 ± 3.34 / 11.90 ± 3.32 | 11.28 / 11.48 | 53.0 / 52.4 | 59 of 100 | 34 / 7 / 0 | `runs/cell_ppo_ego_rbf_sym_pool4_safe_seed0`, `results/cell_ppo_ego_rbf_sym_pool4_safe_seed0.csv` |

Notes on E62 to E65:
- E62 (`SafeTeacher`) cuts expert deaths from 35 of 100 (33 body, 2 wall) down to 11 of 100 (11 body, 0 wall) and raises 60 s timeouts from 65 to 89 of 100.
- E63 confirms that running cell-move KL-PPO 3x longer with a looser KL penalty (0.02) improves survival (61 of 100 timeouts, 39 total deaths vs 48 in E42) without exceeding the 500k kl=0.05 seed-0 food peak (12.24 / 11.58).
- E64 and E65 show that `SafeTeacher` cloning plateaus at 11.38 / 10.48 with the shallow 3-layer `EgoPolicy` (4x4 far-view pooling), and cell-move KL-PPO on top lifts it by +0.30 / +1.42 food to 11.68 / 11.90 (highest random-start score so far, 0 boundary deaths).
