#!/usr/bin/env bash
# Evaluate final policies by default (override with EVAL_TARGETS or EVAL_ALL=1), skipping latest.pt.
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")/.."
root=${1:-.}
shopt -s nullglob
weights=()
if [[ "${EVAL_ALL:-0}" == "1" ]]; then
    for weight in "$root"/checkpoints/*/*.pt; do
        [[ "$(basename "$weight")" == "latest.pt" ]] && continue
        weights+=("$weight")
    done
else
    read -r -a targets <<< "${EVAL_TARGETS:-final.pt}"
    for target in "${targets[@]}"; do
        [[ "$target" == "latest.pt" ]] && continue
        for weight in "$root"/checkpoints/*/"$target"; do
            weights+=("$weight")
        done
    done
fi
if (( ${#weights[@]} == 0 )); then
    echo "No matching checkpoints under $root/checkpoints" >&2
    exit 1
fi
for weight in "${weights[@]}"; do
    run=$(basename "$(dirname "$weight")")
    name=$(basename "$weight" .pt)
    dest="$root/outputs/runs/$run/offline/$name.jsonl"
    if [[ "${FORCE:-0}" != "1" && -s "$dest" ]]; then
        continue
    fi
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
