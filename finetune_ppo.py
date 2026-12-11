"""PPO for the ego-centered policy with Stable-Baselines3: fine-tuning of the cloned policy, or from scratch."""
import argparse
import json
import time

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from ego_policy import POOL, EgoPolicy
from evaluate import MAX_STEPS, REPEAT, evaluate
from train_ppo import P_RANDOM, RUNS, FoodLogger
from visual_env import PALETTE, VisualSnake

N_ENVS = 16
WARMUP = 200_000  # steps in which only the critic learns, the cloned actor stays fixed
# 16k samples per update: food comes about once per 700 steps, so small batches see too few rewards
PPO_KWARGS = dict(n_steps=1024, batch_size=512, n_epochs=4, learning_rate=1e-5,
                  gamma=0.997, gae_lambda=0.95, clip_range=0.1, ent_coef=0.0)
SCRATCH_KWARGS = dict(PPO_KWARGS, learning_rate=2.5e-4, clip_range=0.2, ent_coef=0.01)  # usual PPO settings


class EgoExtractor(BaseFeaturesExtractor):
    """The body of EgoPolicy as an SB3 feature extractor. Input: RGB frames (B, 3, 80, 80), values 0-255."""

    def __init__(self, observation_space, use_rbf, pool=POOL, arch="cnn"):
        net = EgoPolicy(use_rbf, pool, arch=arch)
        super().__init__(observation_space, features_dim=net.features_dim)
        self.net = net
        self.register_buffer("colors", torch.tensor(PALETTE, dtype=torch.float32))

    def forward(self, obs):
        rgb = obs.permute(0, 2, 3, 1)
        index = (rgb[:, :, :, None, :] == self.colors).all(-1).float().argmax(-1)  # palette index per cell
        return self.net.features(index)


class ActorWarmup(BaseCallback):
    """Keeps the cloned actor fixed until the critic has seen the warm-up steps."""

    def __init__(self, warmup):
        super().__init__()
        self.warmup = warmup

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        policy = self.model.policy
        train_actor = self.num_timesteps >= self.warmup
        for module in (policy.pi_features_extractor, policy.action_net):
            for parameter in module.parameters():
                parameter.requires_grad_(train_actor)


class PPOAgent:
    def __init__(self, model):
        self.model = model

    def reset(self, seed):
        pass

    def act(self, frame):
        action, _ = self.model.predict(frame.transpose(2, 0, 1), deterministic=True)
        return int(action)


def make_env(repeat, gamma, shaping):
    # shaped reward in training, evaluate() uses the reward of the env
    return VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=P_RANDOM, repeat=repeat,
                       shaping_gamma=gamma, shaping_scale=shaping)


def train(use_rbf, scratch, seed, steps, device, repeat, shaping, symmetry, perception, pool, lr, sharpen):
    kind = "rbf" if use_rbf else "raw"
    variant = f"{'_sym' if symmetry else ''}{f'_pool{pool}' if pool != POOL else ''}"  # same suffix as the cloned run
    name = f"ppo_ego_{kind}{'_scratch' if scratch else ''}{variant}{'_perception' if perception else ''}"
    name += f"{f'_repeat{repeat}' if repeat > 1 else ''}{f'_shaping{shaping:g}' if shaping != 1 else ''}"
    name += f"{f'_lr{lr:g}' if lr else ''}{f'_sharp{sharpen:g}' if sharpen != 1 else ''}_seed{seed}"
    kwargs, warmup = (SCRATCH_KWARGS, 0) if scratch else (PPO_KWARGS, WARMUP)
    kwargs = dict(kwargs, gamma=kwargs["gamma"] ** repeat)  # same horizon in game time
    if lr:
        kwargs["learning_rate"] = lr
    run = RUNS / name
    env = make_vec_env(make_env, n_envs=N_ENVS, monitor_dir=str(run),
                       env_kwargs=dict(repeat=repeat, gamma=kwargs["gamma"], shaping=shaping),
                       monitor_kwargs=dict(info_keywords=("score", "collision", "steps")))
    policy_kwargs = dict(features_extractor_class=EgoExtractor, features_extractor_kwargs=dict(use_rbf=use_rbf, pool=pool),
                         net_arch=[], share_features_extractor=False, normalize_images=False)
    model = PPO("CnnPolicy", env, seed=1000 * seed, device=device, verbose=1, tensorboard_log=str(RUNS / "tb"),
                policy_kwargs=policy_kwargs, **kwargs)

    if not scratch:
        # actor and critic both start from the cloned network, the value output starts untrained
        cloned = torch.load(RUNS / f"clone_{kind}{variant}{f'_seed{seed}' if seed else ''}" / "policy.pt",
                            map_location="cpu")
        model.policy.pi_features_extractor.net.load_state_dict(cloned)
        model.policy.vf_features_extractor.net.load_state_dict(cloned)
        # logits scaled by sharpen: sampled actions then follow the most probable action more closely
        model.policy.action_net.load_state_dict({"weight": sharpen * cloned["actor.weight"],
                                                 "bias": sharpen * cloned["actor.bias"]})

    if perception:
        # features from perception.py --ego, the action and value outputs start untrained
        state = torch.load(RUNS / f"perception_ego_rbf{f'_seed{seed}' if seed else ''}" / "encoder.pt", map_location="cpu")
        model.policy.pi_features_extractor.net.load_state_dict(state)
        model.policy.vf_features_extractor.net.load_state_dict(state)

    start = time.time()
    checkpoints = CheckpointCallback(1_000_000 // N_ENVS, str(run), name_prefix="model")
    model.learn(steps, callback=[checkpoints, FoodLogger(), ActorWarmup(warmup)], tb_log_name=name)
    minutes = (time.time() - start) / 60
    model.save(run / "model")
    start_from = "random weights" if scratch else "the policy cloned with DAgger"
    config = dict(method=f"PPO on the ego-centered policy ({kind}), starting from {start_from}", seed=seed, steps=steps,
                  train_minutes=minutes, device=str(model.device), n_envs=N_ENVS, p_random=P_RANDOM,
                  max_steps=MAX_STEPS, repeat=repeat, warmup=warmup, **kwargs,
                  reward=f"env reward + {shaping:g} * (gamma * phi(s') - phi(s)), phi = 1 - manhattan(head, food) / 160")
    (run / "config.json").write_text(json.dumps(config, indent=2))
    print(f"trained {name} in {minutes:.1f} min", flush=True)
    evaluate(PPOAgent(model), name, repeat=repeat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="feed normalized RGB instead of RBF features")
    parser.add_argument("--scratch", action="store_true", help="start from random weights instead of the cloned policy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--repeat", type=int, default=REPEAT, help="env steps per decision")
    parser.add_argument("--shaping", type=float, default=1.0, help="scale of the shaping term")
    parser.add_argument("--symmetry", action="store_true", help="start from the policy cloned with --symmetry")
    parser.add_argument("--perception", action="store_true", help="with --scratch: start from the perception features")
    parser.add_argument("--pool", type=int, default=POOL, help="max-pooling of the far view")
    parser.add_argument("--lr", type=float, default=None, help="learning rate instead of the default of the mode")
    parser.add_argument("--sharpen", type=float, default=1.0, help="scale of the cloned actor's logits")
    args = parser.parse_args()
    train(not args.raw, args.scratch, args.seed, args.steps, args.device, args.repeat, args.shaping, args.symmetry,
          args.perception, args.pool, args.lr, args.sharpen)
