"""Registers Snake-v0, the 2D reference environment of the project spec."""
from gymnasium.envs.registration import register

# Same settings as the spec command:
# python snake.py --base-speed 4 --acceleration 2 --max-speed 512 \
#   --walls 0.01 --growth 20 --size 80 --deceleration 80
# pixels stays at the gym default of 640 (the renderer rejects 600).
register(
    id="Snake-v0",
    entry_point="snake_env:SnakeEnv",
    kwargs=dict(size=80, wall_density=0.01, base_speed=4.0, max_speed=512.0,
                acceleration=2.0, deceleration=80.0, growth=20, dt=1/60),
)
