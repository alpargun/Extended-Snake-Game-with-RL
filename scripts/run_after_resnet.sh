#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

WATCH_PID="${1:-70594}"
echo "=== Waiting for run_resnet_seeds.sh (PID $WATCH_PID) to finish ==="
while kill -0 "$WATCH_PID" 2>/dev/null; do
    sleep 60
done
echo "=== PID $WATCH_PID finished at $(date). Starting follow-up queue ==="

echo "=== Part 1: 8-fold TTA and 3-seed ensemble eval on EgoResNet ==="
.venv/bin/python eval_tta.py --device mps --episodes 50

echo "=== Part 2: Cell-move KL-PPO on EgoResNet SafeTeacher (seed 1) ==="
.venv/bin/python cell_ppo.py --symmetry --pool 2 --arch resnet --safe-teacher --steps 500000 --seed 1

echo "=== Part 3: Cell-move KL-PPO on EgoResNet SafeTeacher (seed 2) ==="
.venv/bin/python cell_ppo.py --symmetry --pool 2 --arch resnet --safe-teacher --steps 500000 --seed 2

echo "=== Overnight follow-up queue complete at $(date) ==="
