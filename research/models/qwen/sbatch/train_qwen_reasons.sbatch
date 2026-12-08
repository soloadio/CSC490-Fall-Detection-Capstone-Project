#!/bin/bash
#SBATCH --job-name=qwen_reasons
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=08:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Qwen2-VL-7B LoRA with the evidence sentence in the loss (rationale distillation, same reasons file as the Gemma
# reasons adapter); otherwise the same settings as Solomon's r16_all3 (train_qwen.sbatch). Resumes from <out>/checkpoint.
#   sbatch --time=00:30:00 train_qwen_reasons.sbatch --out $LORA/qwen_smoke --max-steps 3
#   sbatch train_qwen_reasons.sbatch --out $LORA/qwen_r16_reasons
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python3 -u "$REPO/research/models/qwen/train_lora_qwen.py" \
    --model $MODELS/qwen2-vl-7b-instruct \
    --reasons $WORK/reasons/reasons.jsonl "$@"
