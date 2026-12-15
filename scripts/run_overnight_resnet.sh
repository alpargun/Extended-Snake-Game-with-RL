#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Part 1: EgoResNet (pool=2, symmetry, SafeTeacher) + 16 DAgger rounds (seed 0) ==="
.venv/bin/python clone.py --symmetry --pool 2 --arch resnet --safe-teacher --steps 6000 --dagger 16 --episodes 50 --seed 0

echo "=== Part 2: Cell-move KL-PPO on EgoResNet SafeTeacher policy (500k cell moves, seed 0) ==="
.venv/bin/python cell_ppo.py --symmetry --pool 2 --arch resnet --safe-teacher --steps 500000 --seed 0

echo "=== EgoResNet overnight run complete ==="
