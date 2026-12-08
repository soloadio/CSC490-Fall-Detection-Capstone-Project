#!/bin/bash
#SBATCH --job-name=qwen_px_occ
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# The full-resolution Qwen adapter (qwen_r16_reasons_px346k) on the fake-occlusion clips (occlusion_exp.py), so
# research/verify/room_rules.py can compare room rules with it:
#   room_rules.py --qwen $WORK/verify_qwen_px346k --qwen-occ $WORK/occlusion/qwen_px346k
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
O=$WORK/occlusion
python3 $REPO/research/models/qwen/verify_qwen.py --clips-dir $O --out $O/qwen_px346k \
    --lists clips_mv.jsonl --adapter $LORA/qwen_r16_reasons_px346k/adapter --max-pixels 345600
