#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$project_dir"
experiment_python="${PEPPILOT_PYTHON:-python3.12}"
experiment_env="${PEPPILOT_VENV:-$project_dir/.venv-experiments}"
"$experiment_python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "This frozen development environment uses Python 3.12"'
if [[ ! -e "$experiment_env" ]]; then
  "$experiment_python" -m venv "$experiment_env"
fi
"$experiment_env/bin/python" -m pip install -r examples/icml2027/deploy/requirements-py312.lock
"$experiment_env/bin/python" -m pip install --no-deps -e .
"$experiment_env/bin/python" examples/icml2027/deploy/preflight_host.py
