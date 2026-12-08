#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")/.."
for cfg in multistage_ppo_impala multistage_ppo_nature; do
    python -m src.training.train_onpolicy --config "$cfg" --seed 42 "$@"
done
