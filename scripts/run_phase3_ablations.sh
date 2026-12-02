#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")/.."
source scripts/dqn_seeds.sh
for cfg in dqn_vanilla; do
    run_dqn_pair "$cfg" 42 123 "$@"
done
for cfg in ablation_ppo_raw_reward ablation_ppo_fixed_start ablation_ppo_sparse ablation_icm_sparse ablation_icm_pure_curiosity; do
    for seed in 42 123; do
        python -m src.training.train_onpolicy --config "$cfg" --seed "$seed" "$@"
    done
done
