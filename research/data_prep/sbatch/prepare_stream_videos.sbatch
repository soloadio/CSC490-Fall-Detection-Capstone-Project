#!/bin/bash
#SBATCH --job-name=stream_videos
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)  # submit from inside the repository
eval "$(python3 "$REPO/research/settings.py" --shell)"  # WORK, MODELS, LORA, GROUP, VENV_ML, ... (research/config.yaml)
# Rebuild OmniFall's EDF and MCFD MP4s (correct timing: EDF .bin frames -> 30 fps, MCFD 120 fps header
# reinterpreted as 30) from the downloads already in the cache, for eval_stream.py. UP-Fall needs no
# videos: eval_stream.py reads its timestamped PNGs straight from the camera zips.
# usage: sbatch prepare_stream_videos.sbatch
if command -v module >/dev/null; then module load gcc arrow/24.0.0 python/3.11; fi  # Alliance software modules
export OMNIFALL_DOWNLOAD_DIR=$WORK/omnifall_cache/downloads
V=$WORK/stream_eval/videos
omnifall prepare edf -y --archive $OMNIFALL_DOWNLOAD_DIR/edf/unpacked --video-dir $V/edf --workers 8
omnifall prepare mcfd -y --archive $OMNIFALL_DOWNLOAD_DIR/mcfd --video-dir $V/mcfd --workers 8
omnifall verify edf --video-dir $V/edf
omnifall verify mcfd --video-dir $V/mcfd
