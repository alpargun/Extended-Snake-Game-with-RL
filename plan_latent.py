"""Plays with the latent world model: a tree search over the next moves, the cloned policy as the prior.

At every cell move the frame is encoded, and the search expands the three moves that do not
reverse, down to --depth moves, backing up
    Q = -p_death + (1 - p_death) * (p_food + gamma * max Q of the next move) + prior_weight * log_pi
with the value head at the leaves. The cloned policy (E42) picks the move unless the search
finds a move better by more than --margin. Without --margin the search alone decides.
With --survival the search ignores food and value: Q is minus the chance to die within
--depth moves, so it only steps in when the policy's move looks deadly.
Between cell moves the chosen direction is pressed at every step, as in the expert labels.
"""
import argparse

import numpy as np
import torch

from cell_world_model import GAMMA
from clone import to_index
from ego_policy import EgoPolicy
from evaluate import EVAL_SEEDS, evaluate
from latent_world_model import PRETRAINED, LatentWorldModel
from train_ppo import RUNS

MOVES = {(0, -1): 1, (0, 1): 2, (-1, 0): 3, (1, 0): 4}  # (dx, dy) to action id: up, down, left, right
OPPOSITE = {1: 2, 2: 1, 3: 4, 4: 3}
VALID = torch.tensor([[d for d in (1, 2, 3, 4) if d != OPPOSITE[last]] for last in (1, 2, 3, 4)])


def search(model, z, last, depth, survival=False, prior_weight=0.0):
    """Q of the three moves from latent z (1, LATENT) after a move in direction last.

    When prior_weight > 0, adds prior_weight * log_pi_model(a|z) at every node (KL-regularized
    tree search) so the planner avoids low-probability off-policy branches where dynamics drift.
    """
    levels, dirs = [], torch.tensor([last])
    for _ in range(depth):
        moves = VALID[dirs - 1]  # (N, 3)
        dead = model.death(z).sigmoid().gather(1, moves - 1)
        if prior_weight > 0.0:
            log_pi = model.policy(z).log_softmax(-1).gather(1, moves - 1)
        else:
            log_pi = torch.zeros_like(dead)
        z = model.step(z.repeat_interleave(3, 0), moves.flatten())
        levels.append((model.food(z)[:, 0].sigmoid().view(-1, 3), dead, log_pi))
        dirs = moves.flatten()
    value = model.value(z)[:, 0]
    if survival:
        value, levels = 0 * value, [(0 * food, dead, log_pi) for food, dead, log_pi in levels]
    for food, dead, log_pi in reversed(levels):
        q = -dead + (1 - dead) * (food + GAMMA * value.view(-1, 3)) + prior_weight * log_pi
        value = q.max(1).values
    return q[0], VALID[last - 1]


class Planner:
    def __init__(self, model, prior, depth, margin, survival, prior_weight=0.0):
        self.model, self.prior, self.depth = model, prior, depth
        self.margin, self.survival, self.prior_weight = margin, survival, prior_weight
        self.decisions = self.overrides = 0

    def reset(self, seed):
        self.head = self.last = None
        self.held = 0

    def act(self, frame):
        index = to_index(frame)
        y, x = (int(v) for v in np.argwhere(index == 4)[0])
        if (x, y) != self.head:  # the head entered a new cell: decide again
            if self.head is not None:
                dx, dy = np.sign(x - self.head[0]), np.sign(y - self.head[1])
                self.last = MOVES.get((int(dx), int(dy)), self.last)
            self.head = (x, y)
            self.held = self.decide(torch.tensor(index)[None])
        return self.held

    def decide(self, frame):
        action = int(self.prior(frame)[0].argmax(1))
        if self.last is None:  # no move seen yet
            return action
        # no input or a reversal keeps the snake going straight
        choice = action if action in OPPOSITE and action != OPPOSITE[self.last] else self.last
        q, moves = search(self.model, self.model.encode(frame), self.last, self.depth, self.survival, self.prior_weight)
        best = int(moves[q.argmax()])
        self.decisions += 1
        if best != choice and (self.margin is None or q[moves == choice] < q.max() - self.margin):
            self.overrides += 1
            return best
        return action


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="latent_world_model")
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--margin", type=float, default=None, help="leave out to let the search decide alone")
    parser.add_argument("--survival", action="store_true", help="the search only avoids death")
    parser.add_argument("--prior-weight", type=float, default=0.0, help="KL prior weight on model policy logits")
    parser.add_argument("--episodes", type=int, default=50, help="held-out episodes per start protocol")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    model = LatentWorldModel()
    model.load_state_dict(torch.load(RUNS / args.run / "model.pt", map_location="cpu"))
    prior = EgoPolicy(True, pool=4)
    prior.load_state_dict(torch.load(RUNS / PRETRAINED / "policy.pt", map_location="cpu"))
    agent = Planner(model.eval(), prior.eval(), args.depth, args.margin, args.survival, args.prior_weight)
    name = f"plan_{args.run}_depth{args.depth}{f'_margin{args.margin:g}' if args.margin is not None else ''}"
    name += f"_pw{args.prior_weight:g}" if args.prior_weight > 0 else ""
    name += "_survival" if args.survival else ""
    evaluate(agent, name, seeds=EVAL_SEEDS[:args.episodes])
    print(f"{name}: the search changed the move of the cloned policy in {agent.overrides} of "
          f"{agent.decisions} cell moves", flush=True)
