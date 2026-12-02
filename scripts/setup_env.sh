#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
conda_bin=${CONDA_EXE:-/data/miniconda3/bin/conda}
"$conda_bin" env create --prefix /data/miniconda3/envs/rl-mario --file environment.yml
