"""Gymnasium environment for the 2D grid Snake game."""
from dataclasses import replace
import math

import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import ResetNeeded
import numpy as np

from snake import Config, DIRECTIONS, SnakeGame


class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}
    engine_type = SnakeGame
    actions = (None, "up", "down", "left", "right")

    def __init__(self, config=None, render_mode=None, dt=1/60,
                 max_steps=10000, pixels=640, view=16, **config_kwargs):
        if config is not None and config_kwargs:
            raise ValueError("Use config or configuration keywords, not both")
        self.config = replace(config) if config is not None else Config(**config_kwargs)
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, human, or rgb_array")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if type(pixels) is not int or pixels < 640:
            raise ValueError("pixels must be an integer at least 640")
        if type(view) is not int or not 8 <= view <= 24:
            raise ValueError("view must be an integer between 8 and 24")
        self.render_mode, self.dt, self.max_steps = render_mode, dt, max_steps
        self.pixels, self.view = pixels, view
        self.metadata = {**self.metadata, "render_fps": max(1, round(1/dt))}
        self.action_space = spaces.Discrete(len(self.actions))
        n = self.config.size
        # Body ranks encode order, not just occupancy, so tail movement is known.
        self.observation_space = spaces.Dict({
            "board": spaces.Box(-2, n*n, shape=(n, n), dtype=np.int32),
            # x, y, forward_x, forward_y, speed, progress, pending growth,
            # remaining turn in radians (unwrapped), elapsed decision steps.
            "state": spaces.Box(
                low=np.array([0, 0, -1, -1, 0, 0, 0, -max_steps*math.pi, 0], dtype=np.float64),
                high=np.array([n, n, 1, 1, self.config.max_speed, 1,
                               n*n*self.config.growth, max_steps*math.pi, max_steps], dtype=np.float64),
                dtype=np.float64),
        })
        self.game = None
        self.steps = 0
        self._finished = False
        self._surface = self._renderer = self._clock = self._window = None

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("reset options are not supported; configure at construction")
        if seed is None and self.game is None:
            seed = self.config.seed
        super().reset(seed=seed)
        episode_seed = int(self.np_random.integers(0, 2**63))
        self.game = self.engine_type(replace(self.config, seed=episode_seed))
        self.steps, self._finished = 0, False
        self._renderer = None
        if self.render_mode == "human":
            self.render()
        return self._observation(), self._info()

    def _observation(self):
        game, n = self.game, self.config.size
        board = np.zeros((n, n), dtype=np.int32)
        for x, y in game.walls:
            board[y, x] = -1
        if game.food is not None:
            x, y = game.food
            board[y, x] = -2
        for rank, (x, y) in enumerate(game.snake, 1):
            board[y, x] = rank
        x, y, dx, dy, progress, turn = self._motion_state()
        state = np.array([x, y, dx, dy, game.speed, progress,
                          game.pending_growth, turn, self.steps], dtype=np.float64)
        return {"board": board, "state": state}

    def _motion_state(self):
        x, y = self.game.snake[0]
        dx, dy = DIRECTIONS[self.game.direction]
        return x+.5, y+.5, dx, dy, self.game.progress, 0

    def _surface_height(self):
        return self.pixels+70

    def _info(self):
        return {"score": self.game.score, "length": len(self.game.snake),
                "pending_growth": self.game.pending_growth, "steps": self.steps,
                "message": self.game.message}

    def step(self, action):
        if self.game is None or self._finished:
            raise ResetNeeded("Call reset() before stepping a new episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}")
        reward, terminated = self.game.step(self.actions[int(action)], self.dt)
        self.steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        self._finished = terminated or truncated
        if self.render_mode == "human":
            self.render()
        return self._observation(), float(reward), bool(terminated), bool(truncated), self._info()

    def render(self):
        if self.render_mode is None:
            return None
        if self.game is None:
            raise ResetNeeded("Call reset() before render()")
        import pygame
        if self._surface is None:
            pygame.font.init()  # Never initialize audio; RGB rendering needs no window.
            self._surface = pygame.Surface((self.pixels, self._surface_height()))
        self._draw(pygame)
        if self.render_mode == "rgb_array":
            return pygame.surfarray.array3d(self._surface).transpose(1,0,2).copy()
        if self._window is None:
            pygame.display.init()
            self._window = pygame.display.set_mode(self._surface.get_size())
            pygame.display.set_caption(type(self).__name__)
            self._clock = pygame.time.Clock()
        pygame.event.pump()
        self._window.blit(self._surface,(0,0))
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])

    def _draw(self, pygame):
        palette = np.array([[16,25,39], [100,116,139], [255,101,119],
                            [82,219,179], [255,255,255]], dtype=np.uint8)
        board = self._observation()["board"]
        colors = np.zeros_like(board)
        colors[board == -1] = 1
        colors[board == -2] = 2
        colors[board > 1] = 3
        colors[board == 1] = 4
        small = pygame.surfarray.make_surface(palette[colors].transpose(1,0,2))
        self._surface.fill("#101927")
        self._surface.blit(pygame.transform.scale(small,(self.pixels,self.pixels)),(0,0))
        font = pygame.font.Font(None,24)
        label = f"Score {self.game.score}   Length {len(self.game.snake)}   Speed {self.game.speed:.1f}"
        self._surface.blit(font.render(label,True,"#ffffff"),(12,self.pixels+12))
        self._surface.blit(font.render(self.game.message,True,"#ffffff"),(12,self.pixels+40))

    def close(self):
        if self._window is not None:
            import pygame
            pygame.display.quit()
        self._surface = self._renderer = self._clock = self._window = None

