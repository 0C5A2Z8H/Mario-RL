#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in multistage_ppo_impala multistage_ppo_nature; do
    python -m src.training.train_onpolicy --config "$cfg" --seed 42 "$@"
done
