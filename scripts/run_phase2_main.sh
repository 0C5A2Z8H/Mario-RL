#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")/.."
source scripts/dqn_seeds.sh
for cfg in dqn_double dqn_rainbow_lite; do
    run_dqn_pair "$cfg" 42 123 "$@"
    python -m src.training.train_dqn --config "$cfg" --seed 2026 "$@"
done
for cfg in a2c_1_1 ppo_1_1; do
    for seed in 42 123 2026; do
        python -m src.training.train_onpolicy --config "$cfg" --seed "$seed" "$@"
    done
done
