#!/bin/bash
#SBATCH --job-name=gemma_app
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
if command -v module >/dev/null; then module load gcc python/3.11 ffmpeg 2>/dev/null || module load gcc python/3.11; fi  # Alliance software modules
source $VENV_APP/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False THREADS=2
cd $DEPLOY
python "$REPO/tests/verify_gemma_app.py" 2>&1 | grep -v -i -E 'warn|quantize_per_tensor|Loading weights'
