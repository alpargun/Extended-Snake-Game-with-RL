#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== EgoResNet (pool=2, symmetry, SafeTeacher) + 16 DAgger rounds (seed 1) ==="
.venv/bin/python clone.py --symmetry --pool 2 --arch resnet --safe-teacher --steps 6000 --dagger 16 --episodes 50 --seed 1

echo "=== EgoResNet (pool=2, symmetry, SafeTeacher) + 16 DAgger rounds (seed 2) ==="
.venv/bin/python clone.py --symmetry --pool 2 --arch resnet --safe-teacher --steps 6000 --dagger 16 --episodes 50 --seed 2

echo "=== EgoResNet seeds 1 and 2 complete ==="
