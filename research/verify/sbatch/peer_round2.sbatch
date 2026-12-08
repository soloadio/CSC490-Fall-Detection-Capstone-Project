#!/bin/bash
#SBATCH --job-name=peer_round2
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Round 2 of the multi-camera check: Gemma and Qwen re-score each camera with the other cameras' reports in the prompt.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $GROUP
python3 "${SCRIPT:-$REPO/research/verify/peer_round2.py}" score --out $WORK/peer_round2
python3 "${SCRIPT:-$REPO/research/verify/peer_round2.py}" report --out $WORK/peer_round2 | tee $WORK/peer_round2/report.txt
