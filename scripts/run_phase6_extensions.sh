#!/usr/bin/env bash
# Explicit long-training entry point. Preview with --dry-run before budgeting runs.
set -euo pipefail
export LD_LIBRARY_PATH=""
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$PWD
batch=all
dry=0
read -r -a seeds <<< "${SEEDS:-42}"

usage() {
    echo "Usage: SEEDS='42 123' $0 [--batch all|policy|transfer|rainbow] [--root DIR] [--resume] [--dry-run]"
}

while (($#)); do
    case "$1" in
        --root) root=$2; shift 2 ;;
        --batch) batch=$2; shift 2 ;;
        --resume) shift ;; # always enabled, including fresh runs
        --dry-run) dry=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$batch" in
    all|policy|transfer|rainbow) ;;
    *) usage >&2; exit 2 ;;
esac
root=$(realpath -m "$root")
cd "$(dirname "$0")/.."

run_group() {
    local group=$1 trainer=$2 config seed
    local -a command
    shift 2
    if [[ $batch != all && $batch != "$group" ]]; then
        return
    fi
    for config in "$@"; do
        for seed in "${seeds[@]}"; do
            command=(python -m "src.training.train_$trainer" --config "$config" --seed "$seed" --root "$root" --resume)
            if ((dry)); then
                printf '%q ' "${command[@]}"
                printf '\n'
            else
                "${command[@]}"
            fi
        done
    done
}

run_group policy onpolicy ext_ppo_prev_action ext_rnd_pure_curiosity
run_group transfer onpolicy ext_multistage_impala_rad_plr
run_group rainbow dqn ablation_rainbow_no_nstep ablation_rainbow_no_per ablation_rainbow_no_dueling
