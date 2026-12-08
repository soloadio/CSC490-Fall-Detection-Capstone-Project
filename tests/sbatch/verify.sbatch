#!/bin/bash
#SBATCH --job-name=verify_app
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
if command -v module >/dev/null; then module load gcc python/3.11; fi  # Alliance software modules
source $VENV_APP/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False
echo "### app launch test"
cd "$APP"
MODEL_DIR=$WORK/videomae/fallonly_lr5e-5/best python app.py > $DEPLOY/app_launch_$SLURM_JOB_ID.log 2>&1 &
APP_PID=$!
for i in $(seq 1 60); do code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:7860/ || true); [ "$code" = "200" ] && break; sleep 2; done
echo "HTTP status of the app page: $code (after ~$((i*2)) s)"; kill $APP_PID; tail -n 5 $DEPLOY/app_launch_$SLURM_JOB_ID.log
echo "### detector verification"
python $REPO/tests/verify_detector.py
