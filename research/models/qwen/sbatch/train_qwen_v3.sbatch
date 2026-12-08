#!/bin/bash
#SBATCH --job-name=qwen_v3
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Qwen2-VL-7B LoRA, evidence first, full resolution, on the v3 explanations (make_reasons_v3.py). Same settings as
# train_qwen_ef.sbatch (qwen_ef_v2) except the explanations, so the two runs isolate their effect. Resumable.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
python3 -u "$REPO/research/models/qwen/train_lora_qwen.py" \
    --model $MODELS/qwen2-vl-7b-instruct --reasons $WORK/reasons_v3/reasons.jsonl \
    --evidence-first --max-pixels 345600 --out $LORA/qwen_v3 "$@"
