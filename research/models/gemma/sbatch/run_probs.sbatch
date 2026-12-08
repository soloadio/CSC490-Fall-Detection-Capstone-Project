#!/bin/bash
#SBATCH --job-name=gemma_probs
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-3
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# usage: sbatch --export=ALL,EXTRA="--manifest splits/frames32_val.jsonl --scoring gemma_binary_scoring --tag NAME [--adapter DIR]" run_probs.sbatch
if command -v module >/dev/null; then module load gcc python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $GROUP
python3 "$REPO/research/models/gemma/run_probs.py" --k ${K:-32} --shard ${SLURM_ARRAY_TASK_ID}/4 ${EXTRA}
