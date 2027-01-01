#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$project_dir"
experiment_python="${PEPPILOT_EXPERIMENT_PYTHON:-$project_dir/.venv-experiments/bin/python}"
experiment_config="${1:?Pass the real development config JSON}"
experiment_output="${2:?Pass a new output directory}"
experiment_max_runs="${3:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
mkdir -p "$experiment_output"
"$experiment_python" examples/icml2027/deploy/preflight_host.py > "$experiment_output/host.json"
"$experiment_python" -m peppilot.experiments plan --config "$experiment_config" --out "$experiment_output/manifest.json"
"$experiment_python" -m peppilot.experiments preflight --manifest "$experiment_output/manifest.json" > "$experiment_output/preflight.json"
"$experiment_python" -m peppilot.experiments run --manifest "$experiment_output/manifest.json" --out "$experiment_output/runs" --max-runs "$experiment_max_runs" --resume
"$experiment_python" -m peppilot.experiments summary --manifest "$experiment_output/manifest.json" --runs "$experiment_output/runs" --out "$experiment_output/summary"
