#!/bin/bash
#SBATCH --job-name=qwen_v3_eval
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# The evidence-first Qwen adapter (train_qwen_v3.sbatch) on the VideoMAE alarm clips and on the fake-occlusion clips.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
R=$REPO/research
O=$WORK/verify_qwen_v3
A="--adapter $LORA/qwen_v3/adapter --max-pixels 345600 --evidence-first"
python3 $R/models/qwen/verify_qwen.py --out $O $A
python3 $R/verify/verify_alarms.py report --out $O --models lora > $O/report.txt
python3 $R/verify/verify_mv.py report --out $O > $O/report_mv.txt
python3 $R/models/qwen/verify_qwen.py --clips-dir $WORK/occlusion --out $WORK/occlusion/qwen_v3 \
    --lists clips_mv.jsonl $A
