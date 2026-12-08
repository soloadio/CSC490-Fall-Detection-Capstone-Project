#!/bin/bash
#SBATCH --job-name=qwen_ef
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Qwen2-VL-7B LoRA, evidence first (answer = pose description, then verdict), on the pose-only reasons v2
# (make_pose_reasons.py), at full frame resolution (345600 px: up_fall 640x480, mcfd 720x480). Resumes from checkpoint.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
R2=$WORK/reasons_v2
[ -s $R2/reasons.jsonl ] || cat $R2/reasons_shard*of3.jsonl > $R2/reasons.jsonl
python3 -u "$REPO/research/models/qwen/train_lora_qwen.py" \
    --model $MODELS/qwen2-vl-7b-instruct --reasons $R2/reasons.jsonl --evidence-first \
    --max-pixels 345600 --out $LORA/qwen_ef_v2 "$@"
