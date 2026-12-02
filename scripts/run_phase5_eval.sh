#!/usr/bin/env bash
# Evaluate every saved weight; reports compare final policies for each seed.
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")/.."
root=${1:-.}
shopt -s nullglob
weights=("$root"/checkpoints/*/*.pt)
if (( ${#weights[@]} == 0 )); then
    echo "No checkpoints under $root/checkpoints" >&2
    exit 1
fi
for weight in "${weights[@]}"; do
    run=$(basename "$(dirname "$weight")")
    name=$(basename "$weight" .pt)
    dest="$root/outputs/runs/$run/offline/$name.jsonl"
    mkdir -p "$(dirname "$dest")"
    temp=$(mktemp "$dest.XXXXXX")
    trap 'rm -f -- "$temp"' EXIT
    python -m src.eval.evaluate "$weight" --device "${DEVICE:-cuda}" \
        --num-envs "${EVAL_NUM_ENVS:-10}" --episodes "${EVAL_EPISODES:-20}" --output "$temp"
    mv -f -- "$temp" "$dest"
    trap - EXIT
done
python scripts/plot_curves.py --root "$root"
python scripts/generate_videos.py --root "$root"
python scripts/generate_report_assets.py --root "$root"
