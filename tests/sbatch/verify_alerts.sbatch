#!/bin/bash
#SBATCH --job-name=verify_alerts
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
if command -v module >/dev/null; then module load gcc python/3.11 ffmpeg 2>/dev/null || module load gcc python/3.11; fi  # Alliance software modules
source $VENV_APP/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False THREADS=2
cd "$APP"
echo "### app launch test"
MODEL_DIR=$WORK/videomae/fallonly_lr5e-5/best python app.py > $DEPLOY/app_launch_$SLURM_JOB_ID.log 2>&1 &
APP_PID=$!
for i in $(seq 1 60); do code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:7860/?room=lab&cam=door" || true); [ "$code" = "200" ] && break; sleep 2; done
echo "HTTP status of the app page: $code (after ~$((i*2)) s)"; kill $APP_PID; grep -i -E 'error|traceback' $DEPLOY/app_launch_$SLURM_JOB_ID.log | head
echo "### two phones in one room"
python $REPO/tests/verify_alerts.py "${ALERT_TOPIC:?set ALERT_TOPIC to your ntfy topic}" 2>&1 | grep -v -i -E 'warn|quantize_per_tensor|Loading weights'
