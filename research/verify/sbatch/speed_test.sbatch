#!/bin/bash
#SBATCH --job-name=speed_test
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# speed_test.py: do the trained checkers tell falls from deliberate downward movements? Resumable.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
python3 -u $REPO/research/verify/speed_test.py --out $WORK/speed_test "$@"
