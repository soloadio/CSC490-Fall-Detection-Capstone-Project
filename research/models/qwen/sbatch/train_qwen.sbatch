#!/bin/bash
#SBATCH --job-name=qwen_lora
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)

# Usage (all args go to train_lora_qwen.py):
#   sbatch --time=00:30:00 train_qwen.sbatch --out $WORK/qwen/lora/smoke --max-steps 5    feasibility test
#   sbatch train_qwen.sbatch --out $WORK/qwen/lora/r16                                    full run (resumes)
set -e
if command -v module >/dev/null; then module load python/3.11 2>/dev/null || module load python; fi  # Alliance software modules
source $VENV_ML/bin/activate
export HF_HOME=${HF_HOME:-$WORK/.cache/huggingface}
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
python -u $REPO/research/models/qwen/train_lora_qwen.py "$@"
