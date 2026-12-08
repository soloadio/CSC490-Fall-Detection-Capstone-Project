#!/bin/bash
#SBATCH --job-name=eviora_gemma
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# EVIORA-HAR step 2a: deployed Gemma checker (gemma_r16_reasons_syn) on every clip. Resumable.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
cd $GROUP
python3 -u "$REPO/research/verify/verify_alarms.py" score --out $WORK/eviora/eval --clips clips_eviora.jsonl --models lora \
    --adapter $LORA/gemma_r16_reasons_syn/adapter
