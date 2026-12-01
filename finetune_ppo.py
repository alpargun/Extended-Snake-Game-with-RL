"""PPO fine-tuning of the cloned ego-centered policy with Stable-Baselines3, on the env reward."""
import argparse
import json
import time

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from ego_policy import EgoPolicy
from evaluate import MAX_STEPS, REPEAT, evaluate
from train_ppo import N_ENVS, P_RANDOM, RUNS, FoodLogger
from visual_env import PALETTE, VisualSnake

WARMUP = 100_000  # steps in which only the critic learns, the cloned actor stays fixed
PPO_KWARGS = dict(n_steps=512, batch_size=256, n_epochs=4, learning_rate=3e-5,
                  gamma=0.997, gae_lambda=0.95, clip_range=0.1, ent_coef=0.0)


class EgoExtractor(BaseFeaturesExtractor):
    """The body of EgoPolicy as an SB3 feature extractor. Input: RGB frames (B, 3, 80, 80), values 0-255."""

    def __init__(self, observation_space, use_rbf):
        super().__init__(observation_space, features_dim=256)
        self.net = EgoPolicy(use_rbf)
        self.register_buffer("colors", torch.tensor(PALETTE, dtype=torch.float32))

    def forward(self, obs):
        rgb = obs.permute(0, 2, 3, 1)
        index = (rgb[:, :, :, None, :] == self.colors).all(-1).float().argmax(-1)  # palette index per cell
        return self.net.features(index)


class ActorWarmup(BaseCallback):
    """Keeps the cloned actor fixed until the critic has seen WARMUP steps."""

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        policy = self.model.policy
        train_actor = self.num_timesteps >= WARMUP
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


def make_env():
    return VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=P_RANDOM, repeat=REPEAT)


def train(use_rbf, seed, steps, device):
    kind = "rbf" if use_rbf else "raw"
    name = f"ppo_ego_{kind}_seed{seed}"
    run = RUNS / name
    env = make_vec_env(make_env, n_envs=N_ENVS, monitor_dir=str(run),
                       monitor_kwargs=dict(info_keywords=("score", "collision", "steps")))
    policy_kwargs = dict(features_extractor_class=EgoExtractor, features_extractor_kwargs=dict(use_rbf=use_rbf),
                         net_arch=[], share_features_extractor=False, normalize_images=False)
    model = PPO("CnnPolicy", env, seed=1000 * seed, device=device, verbose=1, tensorboard_log=str(RUNS / "tb"),
                policy_kwargs=policy_kwargs, **PPO_KWARGS)

    # actor and critic both start from the cloned network, the value output starts untrained
    cloned = torch.load(RUNS / f"clone_{kind}" / "policy.pt", map_location="cpu")
    model.policy.pi_features_extractor.net.load_state_dict(cloned)
    model.policy.vf_features_extractor.net.load_state_dict(cloned)
    model.policy.action_net.load_state_dict({"weight": cloned["actor.weight"], "bias": cloned["actor.bias"]})

    start = time.time()
    checkpoints = CheckpointCallback(1_000_000 // N_ENVS, str(run), name_prefix="model")
    model.learn(steps, callback=[checkpoints, FoodLogger(), ActorWarmup()], tb_log_name=name)
    minutes = (time.time() - start) / 60
    model.save(run / "model")
    config = dict(method=f"ego-centered policy ({kind}), cloned with DAgger, then PPO", seed=seed, steps=steps,
                  train_minutes=minutes, device=str(model.device), n_envs=N_ENVS, p_random=P_RANDOM,
                  max_steps=MAX_STEPS, repeat=REPEAT, warmup=WARMUP, reward="env reward", **PPO_KWARGS)
    (run / "config.json").write_text(json.dumps(config, indent=2))
    print(f"trained {name} in {minutes:.1f} min", flush=True)
    evaluate(PPOAgent(model), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="feed normalized RGB instead of RBF features")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    train(not args.raw, args.seed, args.steps, args.device)
