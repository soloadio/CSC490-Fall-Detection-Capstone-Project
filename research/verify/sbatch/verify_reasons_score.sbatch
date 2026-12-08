#!/bin/bash
#SBATCH --job-name=reasons_eval
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# The LoRA retrained with reasons, on the same alarm clips as the old adapter (single- and multi-camera).
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $GROUP
A=$LORA/r16_reasons_ep1/adapter
python3 "$REPO/research/verify/verify_alarms.py" score --out $WORK/verify_gemma_reasons --models lora --adapter $A
python3 "$REPO/research/verify/verify_alarms.py" score --out $WORK/verify_gemma_reasons --clips clips_mv.jsonl --models lora --adapter $A
