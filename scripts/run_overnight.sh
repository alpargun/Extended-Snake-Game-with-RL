#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Part 1 (Option B): Longer cell-move KL-PPO on E42 seed 0 (1.5M cell moves) ==="
.venv/bin/python cell_ppo.py --symmetry --pool 4 --steps 1500000 --kl-coef 0.02 --lr 3e-5 --tag 1500k --seed 0

echo "=== Part 2a (Option A): SafeTeacher cloning + 16 DAgger rounds (seed 0) ==="
.venv/bin/python clone.py --symmetry --pool 4 --dagger 16 --episodes 50 --safe-teacher --seed 0

echo "=== Part 2b (Option A): Cell-move KL-PPO on SafeTeacher cloned policy (500k cell moves) ==="
.venv/bin/python cell_ppo.py --symmetry --pool 4 --safe-teacher --steps 500000 --seed 0

echo "=== Overnight run complete ==="
