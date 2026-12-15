#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/4] Prior-weighted search on existing latent_world_model (pw=0.3) ==="
.venv/bin/python plan_latent.py --depth 6 --margin 0.1 --prior-weight 0.3

echo "=== [2/4] Prior-weighted search on existing latent_world_model (pw=0.6) ==="
.venv/bin/python plan_latent.py --depth 6 --margin 0.1 --prior-weight 0.6

echo "=== [3/4] Train latent_world_model with clean noise=0 value targets ==="
.venv/bin/python latent_world_model.py --clean-value --steps 10000 --device mps

echo "=== [4/4] Prior-weighted search on clean-value latent_world_model (pw=0.3) ==="
.venv/bin/python plan_latent.py --run latent_world_model_cleanval --depth 6 --margin 0.1 --prior-weight 0.3

echo "=== PHASE 3 COMPLETE ==="
