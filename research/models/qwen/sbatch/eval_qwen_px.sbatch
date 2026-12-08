#!/bin/bash
#SBATCH --job-name=qwen_px_eval
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Qwen reasons adapter trained at full UP-Fall resolution (--max-pixels 345600: up_fall 640x480 and mcfd 720x480 frames at full size) on the VideoMAE alarm clips.
# Compare with $WORK/verify_qwen_reasons (same training at 78000 pixels per frame).
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
R=$REPO/research
O=$WORK/verify_qwen_px346k
python3 $R/models/qwen/verify_qwen.py --out $O --adapter $LORA/qwen_r16_reasons_px346k/adapter --max-pixels 345600
python3 $R/verify/verify_alarms.py report --out $O --models lora > $O/report.txt
python3 $R/verify/verify_mv.py report --out $O > $O/report_mv.txt
