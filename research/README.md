# Research code

One folder per part of the project, in the order the work was done. Each folder's Slurm jobs are in its `sbatch/`
subfolder; submit them from the folder itself (for example `cd models/qwen && sbatch sbatch/train_qwen_v3.sbatch`).

| Folder | What it does | Start with |
|---|---|---|
| `data_prep/` | Make the team splits and the 32-frame clips from EDF, MCFD and UP-Fall | `split_dataset.py`, `split_upfall.py` |
| `data_prep/splits/` | The team's train / val / test lists | `data_prep/splits/README.md` |
| `data_prep/ofsyn/` | Synthetic OF-Syn clips (extra falls and lie-downs) for checker training | `build_ofsyn_clips.py` |
| `data_prep/eviora/` | EVIORA-HAR: real two-camera test with one view blocked by a chair | `eviora_fetch.py`, `eviora_eval.py` |
| `models/gemma/` | Gemma 3 12B: zero-shot scoring, LoRA training and evaluation | `train_lora.py`, `run_probs.py` |
| `models/videomae/` | Fine-tune VideoMAE-base (fall vs no fall) | `train_videomae.py` |
| `pose/` | Pose keypoints and the small temporal pose model | `extract_pose.py`, `train_pose.py` |
| `models/videomae/stream/` | VideoMAE on whole recordings replayed as a live stream; alarm metrics; multi-camera fusion | `eval_stream.py`, `fusion_metrics.py` |
| `models/qwen/` | Qwen2-VL 7B checker: LoRA training, explanations, evaluation | `train_lora_qwen.py`, `verify_qwen.py` |
| `verify/` | VideoMAE raises the alarm, the checkers confirm it (one and several cameras) | `verify_alarms.py`, `verify_mv.py` |
| `results/` | Write-ups with all numbers | `results/results.md` |

## Settings and paths

Shared paths and values are in [`config.yaml`](config.yaml) (a few base folders under `paths:`, shared values under
`system:`). Each folder has its own settings file with one section per script (its command-line defaults and
constants, named after the file): [`data_prep/config.yaml`](data_prep/config.yaml), [`models/config.yaml`](models/config.yaml),
[`pose/config.yaml`](pose/config.yaml), [`verify/config.yaml`](verify/config.yaml) and [`../tests/config.yaml`](../tests/config.yaml).
Command-line flags still override them. No script or job file contains a machine-specific path.

To run on another machine:
1. Copy `config.local.example.yaml` to `config.local.yaml` (not in git) and set `work` (outputs; default `$SCRATCH`,
   else `~/fall_work`), `group` (the team folder with `frames32/` and `splits/frames32_*.jsonl`) and, only for
   `data_prep/split_upfall.py`, `up_fall_raw`. Or export `FALL_WORK`, `FALL_GROUP`, `UPFALL_ROOT`.
2. Put the base models in `<work>/models/` and the Python environment in `<work>/venv-ml/` (or change those entries).
3. Slurm: set your allocation once per session with `export SBATCH_ACCOUNT=<account>` (job files name none), then
   submit from the script's folder, e.g. `cd models/qwen && sbatch sbatch/train_qwen_v3.sbatch`. GPU requests
   (`--gres=gpu:h100:1`) and `module load` lines are for the Alliance clusters; change them for other schedulers.
   Logs go to `slurm-<job id>.out` in the folder you submit from.

`python3 settings.py` prints the resolved settings; `python3 settings.py --shell` prints the paths as shell variables
(what the job files use). Scripts find modules in the other research folders and `app/` through `settings.add_code_paths()`.
The frame lists (`frames32_*.jsonl`) store absolute frame paths of the machine that made them; rebuild them with the
`data_prep/` scripts on a new machine.
