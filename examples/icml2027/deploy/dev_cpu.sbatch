#!/usr/bin/env bash
#SBATCH --job-name=peppilot-dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=peppilot-dev-%j.log
set -euo pipefail
# Submit from the repository root after data preparation and bootstrap.
# This development profile needs CPU resources, not a GPU allocation.
bash examples/icml2027/deploy/run_dev.sh "${1:?config JSON}" "${2:?output directory}" "${3:-2}"
