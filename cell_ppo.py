"""Cell-move PPO for the ego-centered policy with optional KL anchor to a cloned policy.

The environment steps at 60 Hz under the hood while the agent decides once per cell move,
holding its chosen direction until the head enters the next cell (matching Teacher and
plan_latent.py). This fixes the 60 Hz credit-assignment horizon and prevents accidental
mid-cell turns during stochastic exploration, while preserving exact 60 Hz game physics.
"""
import argparse
import json
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import explained_variance

from clone import to_index
from ego_policy import POOL, EgoPolicy
from evaluate import MAX_STEPS, evaluate
from finetune_ppo import ActorWarmup, EgoExtractor
from train_ppo import P_RANDOM, RUNS, FoodLogger
from visual_env import PALETTE, VisualSnake

N_ENVS = 16
WARMUP = 40_000  # cell moves (~400k game frames) where only the critic trains
PPO_KWARGS = dict(n_steps=256, batch_size=256, n_epochs=4, learning_rate=5e-5,
                  gamma=0.985, gae_lambda=0.95, clip_range=0.15, ent_coef=0.005)
SCRATCH_KWARGS = dict(PPO_KWARGS, learning_rate=2.5e-4, clip_range=0.2, ent_coef=0.01)


class CellMoveSnake(gym.Wrapper):
    """Steps VisualSnake at 60 Hz until the head moves into a new cell or the episode ends."""

    def __init__(self, env, shaping_gamma=None, shaping_scale=0.0):
        super().__init__(env)
        self.shaping_gamma = shaping_gamma
        self.shaping_scale = shaping_scale
        self.phi = 0.0

    def _potential(self):
        game = self.env.unwrapped.game
        if game.done or game.food is None:
            return 0.0
        (hx, hy), (fx, fy) = game.snake[0], game.food
        return 1.0 - (abs(hx - fx) + abs(hy - fy)) / (2.0 * game.config.size)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.phi = self._potential()
        return obs, info

    def step(self, action):
        game = self.env.unwrapped.game
        head = game.snake[0]
        total_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            obs, r, terminated, truncated, info = self.env.step(int(action))
            total_reward += r
            if game.snake[0] != head:
                break
        if self.shaping_gamma is not None and self.shaping_scale > 0.0:
            phi = self._potential()
            total_reward += self.shaping_scale * (self.shaping_gamma * phi - self.phi)
            self.phi = phi
        return obs, total_reward, terminated, truncated, info


class KLAnchoredPPO(PPO):
    """SB3 PPO with an optional exact reverse-KL penalty to a frozen reference EgoPolicy."""

    def __init__(self, *args, ref_policy=None, kl_coef=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.ref_policy = ref_policy
        self.kl_coef = kl_coef
        self._palette = torch.tensor(PALETTE, dtype=torch.float32)

    def _obs_to_index(self, obs):
        palette = self._palette.to(obs.device)
        rgb = obs.permute(0, 2, 3, 1)
        return (rgb[:, :, :, None, :] == palette).all(-1).float().argmax(-1)

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses, pg_losses, value_losses, clip_fractions, ref_kls = [], [], [], [], []
        continue_training = True
        actor_trainable = any(p.requires_grad for p in self.policy.action_net.parameters())

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fractions.append(torch.mean((torch.abs(ratio - 1) > clip_range).float()).item())

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                entropy_loss = -torch.mean(-log_prob) if entropy is None else -torch.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                if self.ref_policy is not None and self.kl_coef > 0.0 and actor_trainable:
                    dist = self.policy.get_distribution(rollout_data.observations)
                    log_p = F.log_softmax(dist.distribution.logits, dim=-1)
                    p = log_p.exp()
                    with torch.no_grad():
                        ref_logits, _ = self.ref_policy(self._obs_to_index(rollout_data.observations))
                        log_q = F.log_softmax(ref_logits, dim=-1)
                    ref_kl = (p * (log_p - log_q)).sum(dim=-1).mean()
                    loss = loss + self.kl_coef * ref_kl
                    ref_kls.append(ref_kl.item())

                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = torch.mean((torch.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if ref_kls:
            self.logger.record("train/ref_kl", np.mean(ref_kls))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


class CellPPOAgent:
    """Evaluates at 60 Hz from pixels only, re-querying the policy whenever the head enters a new cell."""

    def __init__(self, model):
        self.model = model

    def reset(self, seed):
        self.head = None
        self.held = 0

    def act(self, frame):
        index = to_index(frame)
        ys, xs = np.where(index == 4)
        head = (int(xs[0]), int(ys[0])) if len(xs) else self.head
        if head != self.head:
            self.head = head
            action, _ = self.model.predict(frame.transpose(2, 0, 1), deterministic=True)
            self.held = int(action)
        return self.held


def make_env(gamma, shaping):
    base = VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=P_RANDOM, repeat=1, shaping_gamma=None)
    return CellMoveSnake(base, shaping_gamma=gamma if shaping > 0 else None, shaping_scale=shaping)


def train(use_rbf, scratch, seed, steps, device, shaping, symmetry, pool, lr, kl_coef, warmup, safe_teacher=False, tag="", arch="cnn"):
    kind = "rbf" if use_rbf else "raw"
    variant = f"{'_sym' if symmetry else ''}{f'_pool{pool}' if pool != POOL else ''}{f'_{arch}' if arch != 'cnn' else ''}{'_safe' if safe_teacher else ''}"
    name = f"cell_ppo_ego_{kind}{'_scratch' if scratch else ''}{variant}"
    name += f"{f'_shaping{shaping:g}' if shaping > 0 else ''}"
    name += f"{f'_kl{kl_coef:g}' if (not scratch and kl_coef != 0.05) else ''}"
    name += f"{f'_lr{lr:g}' if lr else ''}{f'_{tag}' if tag else ''}_seed{seed}"
    kwargs = dict(SCRATCH_KWARGS if scratch else PPO_KWARGS)
    if lr:
        kwargs["learning_rate"] = lr
    warmup = 0 if scratch else warmup
    kl_coef = 0.0 if scratch else kl_coef

    run = RUNS / name
    env = make_vec_env(make_env, n_envs=N_ENVS, monitor_dir=str(run),
                       env_kwargs=dict(gamma=kwargs["gamma"], shaping=shaping),
                       monitor_kwargs=dict(info_keywords=("score", "collision", "steps")))
    policy_kwargs = dict(features_extractor_class=EgoExtractor,
                         features_extractor_kwargs=dict(use_rbf=use_rbf, pool=pool, arch=arch),
                         net_arch=[], share_features_extractor=False, normalize_images=False)

    ref_policy = None
    cloned = None
    if not scratch:
        cloned = torch.load(RUNS / f"clone_{kind}{variant}{f'_seed{seed}' if seed else ''}" / "policy.pt",
                            map_location="cpu")
        if kl_coef > 0.0:
            ref_policy = EgoPolicy(use_rbf, pool, arch=arch)
            ref_policy.load_state_dict(cloned)
            ref_policy.eval()
            for p in ref_policy.parameters():
                p.requires_grad_(False)

    model = KLAnchoredPPO("CnnPolicy", env, seed=1000 * seed, device=device, verbose=1,
                          tensorboard_log=str(RUNS / "tb"), policy_kwargs=policy_kwargs,
                          ref_policy=ref_policy, kl_coef=kl_coef, **kwargs)
    if ref_policy is not None:
        model.ref_policy = ref_policy.to(model.device)

    if cloned is not None:
        model.policy.pi_features_extractor.net.load_state_dict(cloned)
        model.policy.vf_features_extractor.net.load_state_dict(cloned)
        model.policy.action_net.load_state_dict({"weight": cloned["actor.weight"], "bias": cloned["actor.bias"]})

    start = time.time()
    checkpoints = CheckpointCallback(max(1, 250_000 // N_ENVS), str(run), name_prefix="model")
    model.learn(steps, callback=[checkpoints, FoodLogger(), ActorWarmup(warmup)], tb_log_name=name)
    minutes = (time.time() - start) / 60
    model.save(run / "model")
    config = dict(method=f"Cell-move PPO on ego policy ({kind}), {'from scratch' if scratch else 'from cloned'}",
                  seed=seed, steps=steps, train_minutes=minutes, device=str(model.device), n_envs=N_ENVS,
                  p_random=P_RANDOM, max_steps=MAX_STEPS, warmup=warmup, kl_coef=kl_coef, shaping=shaping, **kwargs)
    (run / "config.json").write_text(json.dumps(config, indent=2))
    print(f"trained {name} in {minutes:.1f} min", flush=True)
    evaluate(CellPPOAgent(model), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=500_000, help="cell-move decisions (~5M game frames)")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--shaping", type=float, default=0.0, help="cell-move potential shaping scale (0 = env reward only)")
    parser.add_argument("--symmetry", action="store_true", help="start from the policy cloned with --symmetry")
    parser.add_argument("--pool", type=int, default=POOL)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--safe-teacher", action="store_true", help="start from the policy cloned with --safe-teacher")
    parser.add_argument("--tag", default="", help="optional suffix for run name")
    parser.add_argument("--arch", default="cnn", choices=("cnn", "resnet"), help="EgoPolicy architecture")
    args = parser.parse_args()
    train(not args.raw, args.scratch, args.seed, args.steps, args.device, args.shaping,
          args.symmetry, args.pool, args.lr, args.kl_coef, args.warmup, args.safe_teacher, args.tag, args.arch)
