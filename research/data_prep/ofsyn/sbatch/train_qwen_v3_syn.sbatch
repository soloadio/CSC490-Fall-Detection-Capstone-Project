#!/bin/bash
#SBATCH --job-name=qwen_v3_syn
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=14:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Same as qwen/sbatch/train_qwen_v3.sbatch (qwen_v3), plus the OF-Syn training clips (370 lie-downs, 234 falls) and their v3
# explanations, so the comparison with qwen_v3 isolates the extra data. Resumable.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
D=$WORK/ofsyn
cat $GROUP/splits/frames32_train.jsonl $D/frames32_train.jsonl > $D/train_plus_syn.jsonl
cat $WORK/reasons_v3/reasons.jsonl $WORK/reasons_ofsyn/reasons.jsonl > $D/reasons_plus_syn.jsonl
python3 -u "$REPO/research/models/qwen/train_lora_qwen.py" \
    --model $MODELS/qwen2-vl-7b-instruct --train $D/train_plus_syn.jsonl \
    --datasets edf,mcfd,up_fall,of_syn --reasons $D/reasons_plus_syn.jsonl \
    --evidence-first --max-pixels 345600 --out $LORA/qwen_v3_syn "$@"
