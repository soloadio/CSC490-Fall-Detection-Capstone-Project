#!/bin/bash
#SBATCH --job-name=videomae
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# usage: sbatch --export=ALL,ARGS="--out $WORK/videomae/lr5e-5 --lr 5e-5" train_videomae.sbatch
if command -v module >/dev/null; then module load gcc python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $GROUP
python3 "$REPO/research/models/videomae/train_videomae.py" ${ARGS}
