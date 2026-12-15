#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/3] train_ppo raw seed 0 (3M steps) ==="
.venv/bin/python train_ppo.py --method raw --seed 0 --steps 3000000 --device mps

echo "=== [2/3] cell_ppo fine-tune E42 seed 0 (500k cell moves) ==="
.venv/bin/python cell_ppo.py --symmetry --pool 4 --seed 0 --steps 500000 --device mps

echo "=== [3/3] cell_ppo scratch seed 0 (500k cell moves, shaping 2.0) ==="
.venv/bin/python cell_ppo.py --scratch --pool 4 --shaping 2.0 --seed 0 --steps 500000 --device mps

echo "=== PHASE 1 COMPLETE ==="
