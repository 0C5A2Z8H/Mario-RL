#!/usr/bin/env bash
# Chain Phase 2 (resuming remaining seeds) -> Phase 3 (ablations/ICM) -> Phase 4 (multi-stage).
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")/.."
bash scripts/run_phase2_main.sh --resume
bash scripts/run_phase3_ablations.sh --resume
bash scripts/run_phase4_multistage.sh --resume
