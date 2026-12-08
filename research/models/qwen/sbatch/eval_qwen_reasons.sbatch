#!/bin/bash
#SBATCH --job-name=qwen_reasons_eval
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# The Qwen reasons adapter (train_qwen_reasons.sbatch) on the VideoMAE alarm clips, then the reports and round 2
# (cameras read each other's reports) with it. Compare with $WORK/verify_qwen (Solomon's r16_all3).
set -e
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11 cuda/13.2; fi  # Alliance software modules
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
R=$REPO/research
O=$WORK/verify_qwen_reasons
python3 $R/models/qwen/verify_qwen.py --out $O --adapter $LORA/qwen_r16_reasons/adapter
python3 $R/verify/verify_alarms.py report --out $O --models lora > $O/report.txt
python3 $R/verify/verify_mv.py report --out $O > $O/report_mv.txt
python3 $R/verify/peer_round2.py score --out $WORK/peer_round2_qwen_reasons --q-dir $O \
    --qwen-adapter $LORA/qwen_r16_reasons/adapter
python3 $R/verify/peer_round2.py report --out $WORK/peer_round2_qwen_reasons --q-dir $O \
    > $WORK/peer_round2_qwen_reasons/report.txt
