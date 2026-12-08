#!/bin/bash
#SBATCH --job-name=eviora_qwen
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# EVIORA-HAR step 2b: deployed Qwen checker (qwen_v3_syn, 345,600 px, evidence first) on every clip. Resumable.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
O=$WORK/eviora/eval
python3 -u $REPO/research/models/qwen/verify_qwen.py --clips-dir $O --out $O/qwen \
    --lists clips_eviora.jsonl --adapter $LORA/qwen_v3_syn/adapter --max-pixels 345600 --evidence-first
