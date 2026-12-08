#!/bin/bash
#SBATCH --job-name=eviora_prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# EVIORA-HAR real-occlusion test, step 1 (CPU): cut 32 frames per clip, VideoMAE (deployed, int8) per clip.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 ffmpeg; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
source $VENV_ML/bin/activate
E=$REPO/research/data_prep/eviora/eviora_eval.py
python3 -u $E frames
python3 -u $E videomae
