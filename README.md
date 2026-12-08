# Multi-camera fall detection with a video screener and vision-language checkers

CSC490 capstone, Group 12. Ordinary phones and laptops become cameras in a room. A small video model watches every
camera and raises a possible fall. Two larger vision-language models then look at the moments around it from every
camera and confirm it. If they confirm it, a push alert goes to a caregiver's phone.

![System architecture](docs/architecture.png)

## Why

Falls are the second-leading cause of unintentional injury deaths worldwide, after road injuries: about 842,000 deaths
in 2023, 71% of them among adults aged 60 and older
([WHO fact sheet on falls](https://www.who.int/news-room/fact-sheets/detail/falls), accessed December 2026). Getting help quickly matters, but
an older adult living alone may not be able to call for it. Existing options each have a gap:

- **Wearable buttons and sensors** only work if they are worn and charged, and a button only helps if the person can still press it.
- **A single camera** cannot see a fall behind a bed, sofa or table.
- **One video model alone** must choose between missing falls and raising many false alarms; caregivers stop trusting
  a system that cries wolf.

Our approach:

1. **Any phone or laptop is a camera.** It streams from a browser tab; no special hardware.
2. **Several cameras per room.** Our hypothesis: cameras that see the same room from different angles catch falls that
   one view misses, for example when furniture blocks it.
3. **Two stages.** A fast screener (VideoMAE, on CPU) is tuned to miss almost nothing. Each of its alarms is then checked
   by vision-language models (Gemma 3 12B and Qwen2-VL 7B, each fine-tuned with LoRA), which remove false alarms and
   say in words what they saw.
4. **Privacy.** Frames stay in memory for a few seconds and are never stored. Alerts carry text only, no images.

## How it works

1. Each camera streams 5 frames per second to the app (a Gradio app on a CPU-only Hugging Face Space). The app keeps
   two short rolling buffers per camera: small frames for the screener and near-full-size frames for the checkers.
2. **Stage 1:** VideoMAE scores the last 3 seconds of every camera twice a second. An alarm is raised at P(fall) ≥ 0.30.
3. **Room rule:** one camera's alarm wakes every camera in the room. After a 1 s wait, the app cuts a 4 s clip
   (32 frames) from each camera.
4. **Stage 2:** the clips go to the two checkers on Modal (cloud GPUs). Each returns P(fall) and a one-sentence reason.
5. **Decision:** if any checker on any camera says P(fall) ≥ 0.5, the dashboard alarms and a push alert is sent
   through [ntfy](https://ntfy.sh).

Details: [app/README.md](app/README.md).

## Datasets

| Dataset | What it is | Used for |
|---|---|---|
| [EDF](https://doi.org/10.5281/zenodo.15494102), [MCFD](https://www.iro.umontreal.ca/~labimage/Dataset/), [UP-Fall](https://sites.google.com/up.edu.mx/har-up/) | Staged falls and daily activities, each filmed by several cameras at once (EDF 2 views, MCFD 8, UP-Fall 2). Frame-level labels from [OmniFall](https://huggingface.co/datasets/simplexsigil2/omnifall) ([paper](https://arxiv.org/abs/2505.19889)). | Training and testing all models; multi-camera tests |
| OF-Syn | Synthetic videos from OmniFall (generated people falling and lying down). | Extra training data for the checkers, mainly lie-downs |
| [EVIORA-HAR](https://zenodo.org/records/22239523) (CC BY-NC 4.0) | 1,133 events, each filmed by two cameras at once: one with a full view, one partly blocked by a chair. | Test only: real occlusion |

We made our own splits ([research/data_prep/splits/](research/data_prep/splits/)): whole scenarios per split for EDF and
MCFD, whole people per split for UP-Fall, so no person or take appears in both training and test. Videos, frames and
model weights are not in git.

## Main results

All numbers are on held-out test data that was used once, after every setting was chosen on validation data.
Full write-ups: [research/results/](research/results/).

**1. The screener catches 93% of falls with few false alarms.** VideoMAE on whole test recordings replayed as a live
stream ([details](research/results/stream_results_fallonly.md)):

| VideoMAE trained on | Falls caught | False alarms | False alarms per hour | Median delay |
|---|---|---|---|---|
| "fall" + "lying after a fall" | 136 / 146 (93.2%) | 59 | 38 | 1.6 s |
| **"fall" only** (deployed) | **136 / 146 (93.2%)** | **7** | **4.5** | **1.2 s** |

Counting only the falling motion as a fall, and not the person lying afterwards, removed 52 of the 59 false alarms
without missing any extra falls. Most were people lying down on purpose.

**2. The checkers remove false alarms and keep real falls.** Each of the screener's test alarms, checked on that
camera's clip ([details](research/results/verification_results.md)):

| Checker | Real falls kept (of 136) | False alarms removed (of 7) |
|---|---|---|
| Gemma 3 12B + LoRA | 134 | 4 |
| Qwen2-VL 7B + LoRA | 133 | **7** |
| Either says fall (the app's rule) | **136** | 4 |

**3. Several cameras catch what one blocked camera misses.** EVIORA-HAR, real two-camera recordings where one camera
is partly blocked by a chair:

| | Falls caught (of 480) | Non-falls alerted (of 653) |
|---|---|---|
| Blocked camera alone | 434 | 196 |
| Full-view camera alone | 478 | 117 |
| **Both cameras, room rule** | **480** | 240 |

The room catches every fall, including the 46 the blocked camera misses on its own. The price is more alerts on
non-falls. In EVIORA-HAR those are older adults sitting down and lying down at home, while the falls were filmed in a
lab with young adults, so this false-alarm number is a rough upper bound, not a measured rate.

**Limits.** All datasets are staged. There are only 7 false alarms in the main test and 4 real lie-downs in the
held-out speed test, so the false-alarm numbers move a lot with one or two events. The system has not been tested in
real homes.

## Repository

| Folder | Contents |
|---|---|
| [app/](app/) | The live app: screener, multi-camera rooms, checkers on Modal (`modal_app.py`), push alerts |
| [research/](research/) | Data preparation, model training and evaluation, one folder per part; see [research/README.md](research/README.md) |
| [research/results/](research/results/) | Write-ups with all numbers |
| [tests/](tests/) | Checks that run the app's real code on replayed recordings |
| [docs/](docs/) | Architecture diagram (Graphviz source and images) |
| [specialized_models/](specialized_models/) | Skeleton-based baseline (YOLOv8-pose + TCN-Transformer) |

Paths and settings for the research code are in `research/config.yaml` and one `config.yaml` per folder; to run on
another machine, see [research/README.md](research/README.md). Trained weights are in the private Hugging Face repo
[CSC490/fall-models](https://huggingface.co/CSC490/fall-models) (ask to join the CSC490 organization).

## Team

Brandon Wong (datasets), Eugene Ang (specialized skeleton model), Solomon Ador-Dionisio (general vision-language
model), Marvin Wu (system integration and multi-camera).
