"""Image observations for Snake-v0: the board as an RGB frame, one pixel per cell."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

import snake_envs  # registers Snake-v0

# colors of SnakeEnv._draw: background, wall, food, body, head
PALETTE = np.array([[16, 25, 39], [100, 116, 139], [255, 101, 119],
                    [82, 219, 179], [255, 255, 255]], dtype=np.uint8)
DIRECTIONS = ("up", "down", "left", "right")  # label ids 0-3 (action id minus 1)


def board_to_image(board):
    """Same pixels as env.render(), without the 8x upscaling."""
    idx = np.zeros(board.shape, dtype=np.intp)
    idx[board == -1] = 1
    idx[board == -2] = 2
    idx[board > 1] = 3
    idx[board == 1] = 4
    return PALETTE[idx]


class VisualSnake(gym.Wrapper):
    """Observations are (size, size, 3) uint8 frames. Simulator state goes to info only.

    p_random is the probability that an episode starts at a random safe position
    with a length drawn uniformly from lengths (inclusive). Otherwise the episode
    uses the default start.

    repeat is the number of env steps per agent step. The action is applied on
    the first one and the others send no input, so the physics stay at 60 Hz.

    shaping_gamma adds the potential-based term scale * (gamma * phi(s') - phi(s))
    to the reward (training only). None returns the reward of the env.
    """

    def __init__(self, env, p_random=0.0, lengths=(5, 40), repeat=1, shaping_gamma=None, shaping_scale=1.0):
        super().__init__(env)
        cfg = env.unwrapped.config
        self.observation_space = spaces.Box(0, 255, (cfg.size, cfg.size, 3), np.uint8)
        self.p_random, self.lengths = p_random, lengths
        self.repeat, self.shaping_gamma, self.shaping_scale = repeat, shaping_gamma, shaping_scale
        self.default_length = cfg.initial_length
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # SnakeEnv builds a new game from its config on every reset
        cfg = self.env.unwrapped.config
        cfg.random_start = bool(self.rng.random() < self.p_random)
        cfg.initial_length = self.default_length
        if cfg.random_start:
            cfg.initial_length = int(self.rng.integers(self.lengths[0], self.lengths[1] + 1))
        obs, info = self.env.reset(seed=seed, options=options)
        self.phi = self._potential()
        return board_to_image(obs["board"]), self._labels(info, 0.0)

    def step(self, action):
        game = self.env.unwrapped.game
        v0 = game.speed
        reward = 0.0
        for i in range(self.repeat):
            obs, r, terminated, truncated, info = self.env.step(action if i == 0 else 0)
            reward += r
            if terminated or truncated:
                break
        accel = (game.speed - v0) / ((i + 1) * self.env.unwrapped.dt)  # mean since the last frame, cells/s^2
        if self.shaping_gamma is not None:
            phi = self._potential()
            reward += self.shaping_scale * (self.shaping_gamma * phi - self.phi)
            self.phi = phi
        return board_to_image(obs["board"]), reward, terminated, truncated, self._labels(info, accel)

    def _potential(self):
        """1 at the food, falling to 0 at the largest distance. 0 once the game is over."""
        game = self.env.unwrapped.game
        if game.done:
            return 0.0
        (hx, hy), (fx, fy) = game.snake[0], game.food
        return 1 - (abs(hx - fx) + abs(hy - fy)) / (2 * game.config.size)

    def _labels(self, info, accel):
        game = self.env.unwrapped.game
        info.update(head=game.snake[0], direction=DIRECTIONS.index(game.direction),
                    speed=game.speed, accel=accel, collision=game.collision_kind)
        return info


if __name__ == "__main__":
    # compare the frames with env.render() over a few random episodes
    env = VisualSnake(gym.make("Snake-v0", render_mode="rgb_array", max_steps=600), p_random=0.5)
    rng = np.random.default_rng(0)
    for seed in range(5):
        frame, info = env.reset(seed=seed)
        done = False
        while not done:
            assert np.array_equal(frame, env.render()[4:640:8, 4:640:8])
            frame, reward, terminated, truncated, info = env.step(int(rng.integers(5)))
            done = terminated or truncated
        print(seed, info)
    print("frames match env.render()")
