"""Plays with the per-cell world model: a tree search over the next moves, the cloned policy as the prior.

At every cell move the frame updates the model state. The search looks at the three moves that
do not reverse, then three again from each, down to --depth moves, and backs up
    Q = -p_death + (1 - p_death) * (p_food + gamma * max Q of the next move)
with the value head at the leaves. The cloned policy (E42) picks the move unless the search
finds a move better by more than --margin. Without --margin the search alone decides.
Between cell moves the chosen direction is pressed at every step, as in the expert labels.
"""
import argparse

import numpy as np
import torch

from cell_world_model import GAMMA, CellWorldModel
from clone import to_index
from ego_policy import EgoPolicy
from evaluate import EVAL_SEEDS, evaluate
from train_ppo import RUNS

PRIOR = "clone_rbf_sym_pool4"  # E42
MOVES = {(0, -1): 1, (0, 1): 2, (-1, 0): 3, (1, 0): 4}  # (dx, dy) to action id: up, down, left, right
OPPOSITE = {1: 2, 2: 1, 3: 4, 4: 3}
VALID = torch.tensor([[d for d in (1, 2, 3, 4) if d != OPPOSITE[last]] for last in (1, 2, 3, 4)])


@torch.no_grad()
def search(model, h, last, depth):
    """Q of the three moves from state h (1, C, 20, 20) after a move in direction last."""
    levels, states, dirs = [], h, torch.tensor([last])
    for _ in range(depth):
        moves = VALID[dirs - 1]  # (N, 3)
        dead = model.death_logits(states).sigmoid().gather(1, moves - 1)
        states = model.step(states.repeat_interleave(3, 0), moves.flatten())
        food = model.food(states)[:, 0].sigmoid().view(-1, 3)
        levels.append((food, dead))
        dirs = moves.flatten()
    value = model.value(states)[:, 0]
    for food, dead in reversed(levels):
        q = -dead + (1 - dead) * (food + GAMMA * value.view(-1, 3))
        value = q.max(1).values
    return q[0], VALID[last - 1]


class Planner:
    def __init__(self, model, prior, depth, margin):
        self.model, self.prior, self.depth, self.margin = model, prior, depth, margin
        self.decisions = self.overrides = 0

    def reset(self, seed):
        self.h = self.head = self.last = None
        self.held = 0

    @torch.no_grad()
    def act(self, frame):
        index = to_index(frame)
        y, x = np.argwhere(index == 4)[0]
        if (x, y) != self.head:  # the head entered a new cell: update the state and decide
            embed = self.model.embed(torch.tensor(index)[None])
            if self.head is None:
                self.h = self.model.correct(embed, torch.zeros_like(embed))
            else:
                self.last = MOVES[(x - self.head[0], y - self.head[1])]
                self.h = self.model.correct(embed, self.model.step(self.h, torch.tensor([self.last])))
            self.head = (x, y)
            self.held = self.decide(index)
        return self.held

    def decide(self, index):
        logits, _ = self.prior(torch.tensor(index)[None])
        action = int(logits.argmax(1))
        if self.last is None:  # no move seen yet
            return action
        # no input or a reversal keeps the snake going straight
        choice = action if action in OPPOSITE and action != OPPOSITE[self.last] else self.last
        q, moves = search(self.model, self.h, self.last, self.depth)
        best = int(moves[q.argmax()])
        self.decisions += 1
        if best != choice and (self.margin is None or q[moves == choice] < q.max() - self.margin):
            self.overrides += 1
            return best
        return action


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=["jepa", "recon"], default="jepa")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--margin", type=float, default=None, help="leave out to let the search decide alone")
    parser.add_argument("--episodes", type=int, default=50, help="held-out episodes per start protocol")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    model = CellWorldModel(args.objective)
    model.load_state_dict(torch.load(RUNS / f"cell_world_model_{args.objective}" / "model.pt", map_location="cpu"))
    prior = EgoPolicy(True, pool=4)
    prior.load_state_dict(torch.load(RUNS / PRIOR / "policy.pt", map_location="cpu"))
    agent = Planner(model.eval(), prior.eval(), args.depth, args.margin)
    name = f"plan_{args.objective}_depth{args.depth}{f'_margin{args.margin:g}' if args.margin is not None else ''}"
    evaluate(agent, name, seeds=EVAL_SEEDS[:args.episodes])
    print(f"{name}: the search changed the move of the cloned policy in {agent.overrides} of "
          f"{agent.decisions} cell moves", flush=True)
