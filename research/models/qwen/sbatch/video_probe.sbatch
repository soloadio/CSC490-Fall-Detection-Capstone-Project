#!/bin/bash
#SBATCH --job-name=video_probe
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# video_probe.py (base Qwen2-VL / Qwen3-VL, images vs video, speed answers). Pass --conditions ...  Resumable.
# Runs in $VENV_ML (PYTHONNOUSERSITE=1): some files of ~/.local are unreadable (Fir OST 101 fault).
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
python3 -u $REPO/research/models/qwen/video_probe.py --out $WORK/video_probe/probe.jsonl "$@"
