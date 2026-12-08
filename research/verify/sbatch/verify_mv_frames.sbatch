#!/bin/bash
#SBATCH --job-name=mv_frames
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# CPU stage: cut the 32-frame clips around VideoMAE's alarms.   usage: sbatch verify_alarms.sbatch
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11; fi  # Alliance software modules
cd $GROUP
python3 "$REPO/research/verify/verify_alarms.py" frames --clips clips_mv.jsonl
