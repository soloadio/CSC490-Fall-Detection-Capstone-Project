#!/bin/bash
#SBATCH --job-name=pose_clf
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Trains the pose classifier on all three datasets, then once per held-out dataset.
if command -v module >/dev/null; then module load gcc python/3.11 cuda/13.2; fi  # Alliance software modules
cd $GROUP
O=$WORK/pose_clf
python3 "$REPO/research/pose/train_pose.py" --out $O/all
python3 "$REPO/research/pose/train_pose.py" --out $O/holdout_edf --datasets mcfd up_fall
python3 "$REPO/research/pose/train_pose.py" --out $O/holdout_mcfd --datasets edf up_fall
python3 "$REPO/research/pose/train_pose.py" --out $O/holdout_up_fall --datasets edf mcfd
