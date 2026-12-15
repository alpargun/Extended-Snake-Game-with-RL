#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/2] cell_ppo fine-tune E42 seed 1 (500k cell moves) ==="
.venv/bin/python cell_ppo.py --symmetry --pool 4 --seed 1 --steps 500000 --device mps

echo "=== [2/2] cell_ppo fine-tune E42 seed 2 (500k cell moves) ==="
.venv/bin/python cell_ppo.py --symmetry --pool 4 --seed 2 --steps 500000 --device mps

echo "=== PHASE 4 SEEDS COMPLETE ==="
