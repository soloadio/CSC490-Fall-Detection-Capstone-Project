#!/bin/bash
#SBATCH --job-name=reasons_ofsyn
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# v3 explanations (make_reasons_v3.py, same writer as reasons_v3) for the OF-Syn training clips, then dedupe.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
Q=$REPO/research/models/qwen
W=$(python3 $Q/pick_writer.py $WORK/video_probe/probe.jsonl)
echo "writer: $W"
A="--train $WORK/ofsyn/frames32_train.jsonl --out $WORK/reasons_ofsyn $W"
python3 -u $Q/make_reasons_v3.py $A --shard 0/1
python3 -u $Q/make_reasons_v3.py $A --dedupe
