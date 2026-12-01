#!/bin/bash
# Submit the five baseline loudness experiments.
# Run on an Anvil login node, after this folder is on ~/kws-v2:
#   bash normalization/submit_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
sbatch normalization/train_peak.slurm
sbatch normalization/train_rms.slurm
sbatch normalization/train_active_rms.slurm
sbatch normalization/train_c0_max.slurm
sbatch normalization/train_pcen.slurm
