#!/bin/bash
# Run one line of a setups file per array task. Empty lines and lines starting with # are skipped.
# Submit from the repository root, setting --array to the number of setup lines in the file:
#   sbatch --array=1-$(grep -cv -e '^\s*#' -e '^\s*$' habrok/setups_baselines.txt)%4 habrok/run_array.sh habrok/setups_baselines.txt
#SBATCH --job-name=dico
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1                 # V100 or A100; use a100:1 to force an A100
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x_%A_%a.out

set -euo pipefail
SETUPS=${1:?usage: sbatch --array=1-N habrok/run_array.sh SETUPS_FILE}
ARGS=$(grep -v -e '^\s*#' -e '^\s*$' "$SETUPS" | sed -n "${SLURM_ARRAY_TASK_ID}p")
[ -n "$ARGS" ] || { echo "No line $SLURM_ARRAY_TASK_ID in $SETUPS"; exit 1; }

module purge
module load Python/3.11.3-GCCcore-12.3.0
source "$HOME/venvs/dico/bin/activate"
export HF_HOME="/scratch/$USER/hf_cache" HF_HUB_OFFLINE=1
export RUN_TAG="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
OUT="runs/$(basename "$SETUPS" .txt)_${RUN_TAG}"

echo "Task $RUN_TAG on $(hostname), GPU $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Arguments: $ARGS"
echo "Start: $(date -Is)"
# $ARGS is unquoted on purpose: the line holds several options.
python -u Main.py $ARGS --output-dir "$OUT"
echo "End: $(date -Is)"
