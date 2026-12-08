#!/bin/bash
#SBATCH --job-name=videomae_hard
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# VideoMAE "fall only" (same settings as fallonly_lr5e-5) + over-sampled speed-confusable clips (--hard-weight 4),
# then the stream replay on val and test and the per-activity false-alarm report against the current model.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
source $VENV_ML/bin/activate
R=$REPO/research
O=$WORK/videomae/fallonly_hard4
S=$WORK/stream_eval/videomae_fallonly_hard4
[ -d $O/best ] || python3 -u $R/models/videomae/train_videomae.py --out $O --pos fall --lr 5e-5 --hard-weight 4 --test
for sp in val test; do
  [ -s $S/scores_$sp.jsonl ] || python3 -u $R/stream/eval_stream.py --split $sp --windows 3.0 --model $O/best --out $S
done
python3 $R/stream/activity_report.py $WORK/stream_eval/videomae_fallonly $S | tee $S/activity_report.txt
