#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in dqn_double dqn_rainbow_lite a2c_1_1 ppo_1_1; do
    for seed in 42 123 2026; do
        python -m src.training.train_onpolicy --config "$cfg" --seed "$seed" "$@"
    done
done
