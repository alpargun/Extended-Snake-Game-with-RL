#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/2] Temporal ego perception (4-frame stack + pre-pool, seed 0) ==="
.venv/bin/python perception.py --ego --stack 4 --prepool --seed 0 --steps 5000 --device mps

echo "=== [2/2] Pre-pool cloning validation check (2 DAgger rounds vs E42) ==="
.venv/bin/python clone.py --symmetry --pool 4 --prepool --dagger 2 --episodes 20 --seed 0 --device mps

echo "=== PHASE 2 COMPLETE ==="
