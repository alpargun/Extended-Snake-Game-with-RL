"""PPO baselines on stacked frames with Stable-Baselines3: raw RGB or RBF features."""
import argparse
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import VecFrameStack
from torch import nn

from evaluate import MAX_STEPS, REPEAT, evaluate
from rbf import RBF
from visual_env import VisualSnake

RUNS = Path(__file__).with_name("runs")
N_STACK = 4   # consecutive frames
N_ENVS = 8
P_RANDOM = 0.5  # share of training episodes with a random start and length
PPO_KWARGS = dict(n_steps=512, batch_size=256, n_epochs=4, learning_rate=2.5e-4,
                  gamma=0.997, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01)


class Encoder(nn.Module):
    """CNN on stacked frames. Input (B, 3k, 80, 80) with values 0-255, output (B, 256)."""

    def __init__(self, n_stack, rbf=None):
        super().__init__()
        self.rbf = rbf
        channels = n_stack * (3 if rbf is None else rbf.out_channels)
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 3, stride=2, padding=1), nn.ReLU(),  # 40x40
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),        # 20x20
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),        # 10x10
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),        # 5x5
            nn.Flatten(), nn.Linear(64 * 5 * 5, 256), nn.ReLU())

    def forward(self, x):
        x = x / 255
        if self.rbf is not None:
            b, _, h, w = x.shape
            x = x.reshape(b, -1, 3, h, w).permute(0, 1, 3, 4, 2)  # RGB on the last axis
            x = self.rbf(x).permute(0, 1, 4, 2, 3).reshape(b, -1, h, w)
        return self.cnn(x)


class SnakeExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, n_stack, use_rbf):
        super().__init__(observation_space, features_dim=256)
        self.encoder = Encoder(n_stack, RBF() if use_rbf else None)

    def forward(self, obs):
        return self.encoder(obs)


class FoodLogger(BaseCallback):
    """Adds the mean food score of the last 100 episodes to the SB3 log."""

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        scores = [episode["score"] for episode in self.model.ep_info_buffer]
        if scores:
            self.logger.record("rollout/ep_food_mean", np.mean(scores))


class StackedPolicy:
    """Gives evaluate() frames to the model the way VecFrameStack does in training."""

    def __init__(self, model):
        self.model = model

    def reset(self, seed):
        self.stack = np.zeros((80, 80, 3 * N_STACK), np.uint8)

    def act(self, frame):
        self.stack = np.concatenate([self.stack[..., 3:], frame], axis=-1)
        action, _ = self.model.predict(self.stack.transpose(2, 0, 1), deterministic=True)
        return int(action)


def make_env():
    # shaped reward in training, evaluate() uses the reward of the env
    return VisualSnake(gym.make("Snake-v0", max_steps=MAX_STEPS), p_random=P_RANDOM,
                       repeat=REPEAT, shaping_gamma=PPO_KWARGS["gamma"])


def train(method, seed, steps, device, pretrained):
    name = f"ppo_{method}{'_perception' if pretrained else ''}_seed{seed}"
    run = RUNS / name
    env = make_vec_env(make_env, n_envs=N_ENVS, monitor_dir=str(run),
                       monitor_kwargs=dict(info_keywords=("score", "collision", "steps")))
    env = VecFrameStack(env, N_STACK)
    policy_kwargs = dict(features_extractor_class=SnakeExtractor,
                         features_extractor_kwargs=dict(n_stack=N_STACK, use_rbf=method == "rbf"),
                         net_arch=dict(pi=[64], vf=[64]), normalize_images=False)
    # env i is seeded with 1000 * seed + i, so runs with different seeds share no episodes
    model = PPO("CnnPolicy", env, seed=1000 * seed, device=device, verbose=1, tensorboard_log=str(RUNS / "tb"),
                policy_kwargs=policy_kwargs, **PPO_KWARGS)
    if pretrained:  # encoder from perception.py, trained on the simulator labels
        encoder = torch.load(RUNS / "perception_rbf" / "encoder.pt", map_location="cpu")
        model.policy.features_extractor.encoder.load_state_dict(encoder)
    start = time.time()
    # a checkpoint every 1M steps, so a long run can be inspected or resumed
    checkpoints = CheckpointCallback(1_000_000 // N_ENVS, str(run), name_prefix="model")
    model.learn(steps, callback=[checkpoints, FoodLogger()], tb_log_name=name)
    minutes = (time.time() - start) / 60
    model.save(run / "model")
    config = dict(method=method, pretrained=pretrained, seed=seed, steps=steps, train_minutes=minutes, device=str(model.device),
                  n_stack=N_STACK, n_envs=N_ENVS, repeat=REPEAT, p_random=P_RANDOM, max_steps=MAX_STEPS, **PPO_KWARGS,
                  reward="env reward + gamma * phi(s') - phi(s), phi = 1 - manhattan(head, food) / 160",
                  platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                  stable_baselines3=stable_baselines3.__version__, gymnasium=gym.__version__)
    (run / "config.json").write_text(json.dumps(config, indent=2))
    print(f"trained {name} in {minutes:.1f} min", flush=True)
    evaluate(StackedPolicy(model), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["raw", "rbf"], default="raw")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pretrained", action="store_true", help="start from the perception encoder (rbf only)")
    args = parser.parse_args()
    train(args.method, args.seed, args.steps, args.device, args.pretrained)
