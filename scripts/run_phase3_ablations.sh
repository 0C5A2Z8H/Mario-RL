#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in dqn_vanilla ablation_ppo_raw_reward ablation_ppo_fixed_start ablation_ppo_sparse ablation_icm_sparse ablation_icm_pure_curiosity; do
    for seed in 42 123; do
        python -m src.training.train_onpolicy --config "$cfg" --seed "$seed" "$@"
    done
done
