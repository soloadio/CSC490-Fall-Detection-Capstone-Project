#!/bin/bash
#SBATCH --job-name=occlusion
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Fake-occlusion test (occlusion_exp.py): blind one camera per event, score it with both checkers, exchange round, report.
# Resumable: every step skips what is already done.
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
R=$REPO/research
O=$WORK/occlusion
[ -f $O/masks.jsonl ] || python3 $R/verify/occlusion_exp.py mask --out $O
python3 $R/verify/verify_alarms.py score --out $O --clips clips_mv.jsonl --models lora \
    --adapter $LORA/r16_reasons_ep1/adapter
python3 $R/models/qwen/verify_qwen.py --clips-dir $O --out $O/qwen --lists clips_mv.jsonl \
    --adapter $LORA/qwen_r16_reasons/adapter
python3 $R/verify/occlusion_exp.py round2 --out $O
python3 $R/verify/occlusion_exp.py report --out $O
