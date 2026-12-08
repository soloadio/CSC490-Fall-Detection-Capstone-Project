#!/bin/bash
#SBATCH --job-name=qwen_probs
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=08:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)

# Usage (all args go to run_probs_qwen.py):
#   sbatch run_qwen.sbatch --limit 5 --check --with-text                         smoke test, 10 classes
#   sbatch run_qwen.sbatch --scoring gemma_binary_scoring --limit 5 --check      smoke test, fall / no_fall
#   sbatch run_qwen.sbatch                                                        full 10-class run
#   for i in 0 1 2 3; do sbatch run_qwen.sbatch --shard $i/4; done              full run on 4 GPUs
set -e
if command -v module >/dev/null; then module load python/3.11 2>/dev/null || module load python; fi  # Alliance software modules
source $VENV_ML/bin/activate
export HF_HOME=${HF_HOME:-$WORK/.cache/huggingface}
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
python -u $REPO/research/models/qwen/run_probs_qwen.py "$@"
