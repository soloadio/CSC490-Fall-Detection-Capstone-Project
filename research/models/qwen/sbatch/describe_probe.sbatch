#!/bin/bash
#SBATCH --job-name=qwen_probe
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# describe_probe.py: base Qwen describing vs Qwen + LoRA (normal / evidence first) on 6 + 25 fall clips.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 $REPO/research/models/qwen/describe_probe.py \
    --adapter $LORA/qwen_r16_reasons_px346k/adapter --max-pixels 345600 --out $WORK/qwen_probe/probe.jsonl
