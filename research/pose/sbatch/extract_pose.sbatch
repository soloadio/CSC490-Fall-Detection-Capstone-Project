#!/bin/bash
#SBATCH --job-name=pose
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# usage: sbatch extract_pose.sbatch      (4 shards over train, val and test)
if command -v module >/dev/null; then module load gcc python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $GROUP
python3 "$REPO/research/pose/extract_pose.py" --shard ${SLURM_ARRAY_TASK_ID}/4
