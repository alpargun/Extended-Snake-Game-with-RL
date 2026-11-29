"""Accelerating Snake: standalone game and deterministic, headless project engine."""
import argparse
from collections import deque
from dataclasses import dataclass
import math
import random


DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


@dataclass
class Config:
    size: int = 200
    wall_density: float = 0.10
    base_speed: float = 8.0
    max_speed: float = 128.0
    acceleration: float = 8.0
    seed: int | None = None
    growth: int = 1
    deceleration: float | None = None
    initial_length: int = 5
    random_start: bool = False

    def __post_init__(self):
        if type(self.growth) is not int or self.growth < 0:
            raise ValueError("growth must be a nonnegative integer")
        if self.size < 10:
            raise ValueError("size must be at least 10")
        if type(self.initial_length) is not int or not 2 <= self.initial_length <= self.size-4:
            raise ValueError("initial_length must be between 2 and size-4")
        if not math.isfinite(self.wall_density) or not 0 <= self.wall_density <= 0.8:
            raise ValueError("wall density must be between 0 and 0.8")
        for value in (self.base_speed, self.max_speed):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("speeds must be positive and finite")
        if not math.isfinite(self.acceleration) or self.acceleration < 0:
            raise ValueError("acceleration must be nonnegative and finite")
        if self.deceleration is not None and (
                not math.isfinite(self.deceleration) or self.deceleration < 0):
            raise ValueError("deceleration must be nonnegative and finite")
        if self.max_speed < self.base_speed:
            raise ValueError("maximum speed must be at least the base speed")


    @property
    def braking_rate(self):
        return self.acceleration if self.deceleration is None else self.deceleration


class SnakeGame:
    """Actions: up/down/left/right or None. step returns reward and terminal flag.

    Time is simulated explicitly, so training does not require a window or sleeps.
    Speed is cells/second; perpendicular turn actions decelerate at the configured rate.
    Reversals are ignored. Every traversed cell is checked, even at high speeds.
    """

    def __init__(self, config=None):
        self.config = config or Config()
        self.reset()

    def reset(self):
        c = self.config
        self.rng = random.Random(c.seed)
        if c.random_start:
            hx = self.rng.randrange(c.initial_length-1, c.size-4)
            hy = self.rng.randrange(c.size)
        else:
            hx = min(c.size-5, max(c.initial_length-1, c.size//2))
            hy = c.size//2
        self.snake = deque((hx-i, hy) for i in range(c.initial_length))
        self.occupied = set(self.snake)
        self.direction = "right"
        self.speed = c.base_speed
        self.straight_time = self.progress = 0.0
        self.score = 0
        self.pending_growth = 0
        self.done = False
        self.message = ""
        self.collision_kind = None
        # Reserve the initial body and a short runway, but retain the exact count.
        reserved = self.occupied | {(hx+i, hy) for i in range(1, 5)}
        self.walls = self._maze_walls(reserved)
        # Flood fill the static map; never place food in a sealed-off pocket.
        self.reachable = {self.snake[0]}
        frontier = deque(self.reachable)
        while frontier:
            x, y = frontier.popleft()
            for dx, dy in DIRECTIONS.values():
                p = x + dx, y + dy
                if self.inside(p) and p not in self.walls and p not in self.reachable:
                    self.reachable.add(p)
                    frontier.append(p)
        self.food = None
        self._place_food()

    def inside(self, p):
        return 0 <= p[0] < self.config.size and 0 <= p[1] < self.config.size

    def _maze_walls(self, reserved):
        """Recursive division creates long walls with doorways, not random dots.

        Stop at the requested density. Very dense maps thicken existing walls
        after subdivision; food placement still uses the reachable component.
        """
        size = self.config.size
        target = int(size * size * self.config.wall_density)
        walls = set()
        regions = [(0, 0, size, size)]
        while regions and len(walls) < target:
            # Divide large rooms first to spread corridors across the board.
            regions.sort(key=lambda r: (r[2]-r[0]) * (r[3]-r[1]))
            x0, y0, x1, y1 = regions.pop()
            width, height = x1-x0, y1-y0
            if max(width, height) < 7 or min(width, height) < 3:
                continue
            vertical = width > height or (width == height and self.rng.choice((True, False)))
            if vertical:
                cut = self.rng.randrange(x0+3, x1-3)
                line = [(cut, y) for y in range(y0, y1)]
                children = [(x0,y0,cut,y1), (cut+1,y0,x1,y1)]
            else:
                cut = self.rng.randrange(y0+3, y1-3)
                line = [(x, cut) for x in range(x0, x1)]
                children = [(x0,y0,x1,cut), (x0,cut+1,x1,y1)]
            # Two-cell doorways leave room for the driving game's angled turns.
            gap = self.rng.randrange(len(line)-1)
            segments = [line[:gap], line[gap+2:]]
            self.rng.shuffle(segments)
            for segment in segments:
                # Avoid creating a lone wall pixel at a doorway.
                if len(segment) < 2:
                    continue
                for cell in segment:
                    if cell not in reserved and len(walls) < target:
                        walls.add(cell)
            regions.extend(children)
        # Densities beyond the thin-wall maze's capacity widen existing walls.
        # This also completes small budgets without scattering isolated points.
        # Reserved cells or a partial final wall can leave an isolated endpoint.
        # Relocate those cells onto existing wall runs below.
        isolated = {p for p in walls if not any(
            (p[0]+dx, p[1]+dy) in walls for dx, dy in DIRECTIONS.values())}
        walls.difference_update(isolated)
        frontier = []
        queued = set(walls) | reserved

        def add_neighbors(cell):
            x, y = cell
            for dx, dy in DIRECTIONS.values():
                p = x+dx, y+dy
                if self.inside(p) and p not in queued:
                    queued.add(p)
                    frontier.append(p)

        if not walls and target:
            walls.add(next((x, y) for y in range(size) for x in range(size)
                           if (x, y) not in reserved))
        for cell in sorted(walls):
            add_neighbors(cell)
        while len(walls) < target:
            index = self.rng.randrange(len(frontier))
            cell = frontier[index]
            frontier[index] = frontier[-1]
            frontier.pop()
            walls.add(cell)
            add_neighbors(cell)
        return walls

    def _place_food(self):
        free = sorted(self.reachable - self.occupied)
        if free:
            self.food = self.rng.choice(free)
        else:
            self.food = None
            self.done = True
            self.message = "You filled the reachable board!"

    def _move(self):
        dx, dy = DIRECTIONS[self.direction]
        x, y = self.snake[0]
        head = x + dx, y + dy
        eating = head == self.food
        growing = self.pending_growth + (self.config.growth if eating else 0) > 0
        # The tail vacates its cell on a non-growing move.
        if (not self.inside(head) or head in self.walls or
                (head in self.occupied and (growing or head != self.snake[-1]))):
            self.done = True
            self.message = "Collision! Press R to restart."
            self.collision_kind = ("boundary" if not self.inside(head) else
                                   "wall" if head in self.walls else "body")
            return -1.0
        if eating:
            self.pending_growth += self.config.growth
        if self.pending_growth:
            self.pending_growth -= 1
        else:
            self.occupied.remove(self.snake.pop())
        self.snake.appendleft(head)
        self.occupied.add(head)
        if eating:
            self.score += 1
            self._place_food()
            return 1.0
        return 0.0

    def step(self, action=None, dt=1 / 60):
        if action is not None and action not in DIRECTIONS:
            raise ValueError("action must be up, down, left, right, or None")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if self.done:
            return 0.0, True
        turning = False
        if action is not None:
            dx, dy = DIRECTIONS[self.direction]
            ax, ay = DIRECTIONS[action]
            if dx * ax + dy * ay == 0:
                self.direction = action
                turning = True
                self.straight_time = 0.0
        reward = 0.0
        # Integrate v*t + a*t^2/2 exactly, splitting at cells and the speed cap.
        # Checking each cell prevents tunneling through walls at high speed.
        while dt > 1e-12 and not self.done:
            limit = self.config.base_speed if turning else self.config.max_speed
            acceleration = (-self.config.braking_rate if self.speed > limit else 0.0) if turning else (
                self.config.acceleration if self.speed < limit else 0.0)
            distance = max(0.0, 1.0 - self.progress)
            if acceleration:
                # Stable positive root of distance = speed*t + acceleration*t^2/2.
                discriminant = self.speed ** 2 + 2 * acceleration * distance
                until_move = (2 * distance / (self.speed + math.sqrt(discriminant))
                              if discriminant >= 0 else math.inf)
                until_cap = (limit - self.speed) / acceleration
            else:
                until_move = distance / self.speed
                until_cap = math.inf
            elapsed = min(dt, until_move, until_cap)
            self.progress += self.speed * elapsed + 0.5 * acceleration * elapsed ** 2
            self.speed = max(self.config.base_speed, min(
                self.config.max_speed, self.speed + acceleration * elapsed))
            if not turning:
                self.straight_time += elapsed
            dt -= elapsed
            if elapsed == until_cap:
                self.speed = limit
            if self.progress >= 1.0 - 1e-10:
                self.progress = 0.0
                reward += self._move()
        return reward, self.done


def play(config, pixels):
    try:
        import pygame
    except ImportError:
        raise SystemExit("Install the display dependency: python3 -m pip install pygame-ce")
    # This game is silent; do not initialize the audio mixer.
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((pixels, pixels + 110))
    pygame.display.set_caption("Accelerating Snake — student project")
    font = pygame.font.Font(None, 24)
    clock = pygame.time.Clock()
    game = SnakeGame(config)
    paused = True
    pending = deque(maxlen=2)
    keys = {pygame.K_UP: "up", pygame.K_w: "up", pygame.K_DOWN: "down",
            pygame.K_s: "down", pygame.K_LEFT: "left", pygame.K_a: "left",
            pygame.K_RIGHT: "right", pygame.K_d: "right"}

    def rect(p):
        x, y = p
        x0, y0 = x * pixels // config.size, y * pixels // config.size
        return (x0, y0, (x + 1) * pixels // config.size - x0,
                (y + 1) * pixels // config.size - y0)

    def background():
        surface = pygame.Surface((pixels, pixels))
        surface.fill("#101927")
        for p in game.walls:
            pygame.draw.rect(surface, "#64748b", rect(p))
        return surface

    board = background()
    running = True
    # Fixed simulation intervals keep acceleration independent of drawing speed.
    accumulator = 0.0
    while running:
        elapsed = min(clock.tick(60) / 1000, 0.1)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game.reset()
                    board = background()
                    paused = True
                    pending.clear()
                    accumulator = 0.0
                elif event.key == pygame.K_SPACE and not game.done:
                    paused = not paused
                    pending.clear()
                    accumulator = 0.0
                elif event.key in keys and not paused and not game.done:
                    if len(pending) < pending.maxlen:
                        pending.append(keys[event.key])
        if not paused and not game.done:
            accumulator += elapsed
            while accumulator >= 1 / 60 and not game.done:
                game.step(pending.popleft() if pending else None)
                accumulator -= 1 / 60
        screen.fill("#101927")
        screen.blit(board, (0, 0))
        if game.food is not None:
            pygame.draw.rect(screen, "#ff6577", rect(game.food))
            # A ring makes the single-cell food visible on a 200×200 board.
            pygame.draw.circle(screen, "#ff6577", pygame.Rect(rect(game.food)).center, 6, 1)
        for p in game.snake:
            pygame.draw.rect(screen, "#52dbb3", rect(p))
        pygame.draw.rect(screen, "#ffffff", rect(game.snake[0]))
        lines = [f"Score: {game.score}    Speed: {game.speed:.1f} cells/s    "
                 f"Walls: {len(game.walls)} ({config.wall_density:.0%})",
                 "Arrows / WASD: steer    Space: start / pause    R: restart    Esc: quit",
                 game.message if game.done else ("Paused — press Space" if paused else
                 f"Acceleration: {config.acceleration:g} / braking: {config.braking_rate:g} cells/s²")]
        for i, line in enumerate(lines):
            screen.blit(font.render(line, True, "#e2e8f0"), (12, pixels + 12 + 30 * i))
        pygame.display.flip()
    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=200, help="cells along each edge")
    parser.add_argument("--walls", type=float, default=0.10, help="wall fraction, 0 to 0.8")
    parser.add_argument("--base-speed", type=float, default=8)
    parser.add_argument("--max-speed", type=float, default=128)
    parser.add_argument("--acceleration", type=float, default=8,
                        help="constant acceleration in cells/second squared (default: 8)")
    parser.add_argument("--deceleration", type=float, default=None,
                        help="turn braking in cells/s² (default: acceleration rate)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--growth", type=int, default=1, help="body cells added per food (default: 1; 0 disables growth)")
    parser.add_argument("--pixels", type=int, default=800, help="board display width in pixels")
    args = parser.parse_args()
    try:
        config = Config(args.size, args.walls, args.base_speed, args.max_speed,
                        args.acceleration, args.seed, growth=args.growth, deceleration=args.deceleration)
        if args.pixels < args.size:
            raise ValueError("pixels must be at least size")
    except ValueError as error:
        parser.error(str(error))
    play(config, args.pixels)


if __name__ == "__main__":
    main()
