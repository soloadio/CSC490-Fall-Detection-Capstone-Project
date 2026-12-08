#!/usr/bin/env python3
"""Real-occlusion test of the multi-camera rule on EVIORA-HAR (fetched with research/data_prep/eviora/eviora_fetch.py).

EVIORA-HAR films each trial with two static cameras at once: CAM1 sees the whole room, CAM2 is partly occluded by a
chair. The trimmed clips (about 3 s each) are paired by file name. Each pair is one "event":
  falls        falling_forward / _sideward / _backward  (healthy adults, lab)
  non-falls    sit-lay and stand-sit                   (older adults, homes and nursing homes)
Falls and non-falls come from different rooms and people, so the non-fall numbers are a weak false-alarm test.

Per clip, as the live app does on one window:
  VideoMAE   16 frames evenly over the clip, short side 224 + centre crop, int8 on CPU; alarm if P(fall) >= 0.30
  checkers   32 frames evenly over the clip at native size; fall if P(fall) >= 0.5 (Gemma + OF-Syn, Qwen v3 + OF-Syn)
Rules compared per pair: CAM1 alone, CAM2 alone (the occluded view), and the room (an alarm on either camera wakes
both, then the alert goes out if any checker on any camera says fall).

Stages (all resumable, writing to --out):
  frames    (CPU) clips_eviora.jsonl + <out>/clips/<clip_id>/fNN.jpg (32 frames) for every clip
  videomae  (CPU) videomae.jsonl: P(fall) per clip
  (then score with the existing scripts, see eviora_eval.sbatch:
     verify/verify_alarms.py score --out <out> --clips clips_eviora.jsonl ...  -> <out>/gemma_lora_clips_eviora.jsonl
     qwen/verify_qwen.py --clips-dir <out> --out <out>/qwen --lists clips_eviora.jsonl ...)
  report    (CPU, light) caught / alerted counts per rule
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
sys.path.insert(0, next(str(d) for p in Path(__file__).resolve().parents for d in (p, p / "research") if (d / "settings.py").is_file()))
import settings as S  # noqa: E402  research/config.yaml
C = S.args("eviora_eval")

APP = Path(__file__).resolve().parents[3] / "app"
SRC = Path(C["src"])
VIDEOMAE = C["videomae"]  # the deployed screener
FALLS = ("falling_forward", "falling_sideward", "falling_backward")
OTHER = ("sit-lay", "stand-sit")
N_FRAMES, ALARM, TAU = 32, 0.30, 0.5


def pairs():
    """[(class, stem)] present on both cameras."""
    out = []
    for cls in FALLS + OTHER:
        c1 = {p.stem for p in (SRC / "CAM1" / cls).glob("*.mp4")}
        c2 = {p.stem for p in (SRC / "CAM2" / cls).glob("*.mp4")}
        out += [(cls, s) for s in sorted(c1 & c2)]
    return out


def read_frames(path, n):
    """n RGB frames evenly spaced over the whole video (native size), decoded with ffmpeg."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                            "stream=width,height,nb_read_packets", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h, total = int(probe[0]), int(probe[1]), int(probe[2])
    want = set(np.linspace(0, total - 1, n).round().astype(int).tolist())
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE)
    frames, size = {}, w * h * 3
    for i in range(total):
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        if i in want:
            frames[i] = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    proc.stdout.close()
    proc.wait()
    idx = sorted(np.linspace(0, total - 1, n).round().astype(int).tolist())
    last = max(frames)
    return [frames.get(i, frames[last]) for i in idx]  # a short read repeats the last decoded frame


def stage_frames(a):
    clips = []
    for cls, stem in pairs():
        for cam in ("CAM1", "CAM2"):
            clips.append({"clip_id": f"{cam}_{stem}", "pair": stem, "cam": cam, "cls": cls,
                          "kind": "fall" if cls in FALLS else "other",
                          "file": str(SRC / cam / cls / f"{stem}.mp4"), "dataset": "eviora"})
    (a.out / "clips_eviora.jsonl").write_text("".join(json.dumps(c) + "\n" for c in clips))
    todo = [c for c in clips if not (a.out / "clips" / c["clip_id"] / "f31.jpg").exists()]
    print(f"{len(clips)} clips ({len(clips) // 2} pairs), {len(todo)} to cut", flush=True)
    for n, c in enumerate(todo, 1):
        try:
            fr = read_frames(c["file"], N_FRAMES)
        except Exception as e:  # noqa: BLE001 - reported, the run continues
            print("FAILED", c["file"], f"{type(e).__name__}: {e}", flush=True)
            continue
        d = a.out / "clips" / c["clip_id"]
        d.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(fr):
            Image.fromarray(im).save(d / f"f{i:02d}.jpg", quality=95)
        if n % 200 == 0:
            print(f"  {n}/{len(todo)}", flush=True)
    print("frames done", flush=True)


def stage_videomae(a):
    sys.path.insert(0, str(APP))
    from detector import FallModel, to_224
    model = FallModel(a.videomae, int8=True)
    clips = [json.loads(l) for l in open(a.out / "clips_eviora.jsonl")]
    out_file = a.out / "videomae.jsonl"
    done = {json.loads(l)["clip_id"] for l in open(out_file)} if out_file.exists() else set()
    todo = [c for c in clips if c["clip_id"] not in done and (a.out / "clips" / c["clip_id"] / "f31.jpg").exists()]
    print(f"VideoMAE: {len(done)} done, {len(todo)} to do", flush=True)
    with open(out_file, "a") as f:
        for n, c in enumerate(todo, 1):
            d = a.out / "clips" / c["clip_id"]
            fr = [to_224(np.asarray(Image.open(d / f"f{i:02d}.jpg"))) for i in range(1, N_FRAMES, 2)]  # 16 of the 32
            f.write(json.dumps({"clip_id": c["clip_id"], "p_fall": round(model.p_fall(fr), 5)}) + "\n")
            if n % 200 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}", flush=True)
    print("videomae done", flush=True)


def load(p):
    return {r["clip_id"]: r["p_fall"] for r in map(json.loads, open(p)) if "p_fall" in r} if p.exists() else {}


def stage_report(a):
    clips = [json.loads(l) for l in open(a.out / "clips_eviora.jsonl")]
    vm = load(a.out / "videomae.jsonl")
    chk = {"Gemma": load(a.out / "gemma_lora_clips_eviora.jsonl"), "Qwen": load(a.out / "qwen" / "gemma_lora_clips_eviora.jsonl")}
    by_pair = {}
    for c in clips:
        by_pair.setdefault(c["pair"], {"cls": c["cls"], "kind": c["kind"]})[c["cam"]] = c["clip_id"]
    ok = {p: v for p, v in by_pair.items()
          if all(v[cam] in vm and all(v[cam] in s for s in chk.values()) for cam in ("CAM1", "CAM2"))}
    print(f"{len(ok)} of {len(by_pair)} pairs fully scored (VideoMAE + both checkers on both cameras)\n")

    def alarm(cid):
        return vm[cid] >= ALARM

    def says_fall(cid, which=("Gemma", "Qwen")):
        return any(chk[m][cid] >= TAU for m in which)

    rules = {
        "VideoMAE alarm, CAM1 (full view)": lambda v: alarm(v["CAM1"]),
        "VideoMAE alarm, CAM2 (occluded)": lambda v: alarm(v["CAM2"]),
        "VideoMAE alarm, either camera": lambda v: alarm(v["CAM1"]) or alarm(v["CAM2"]),
        "Alert, CAM1 alone (alarm + its checkers)": lambda v: alarm(v["CAM1"]) and says_fall(v["CAM1"]),
        "Alert, CAM2 alone (alarm + its checkers)": lambda v: alarm(v["CAM2"]) and says_fall(v["CAM2"]),
        "Alert, room: either alarms, any checker on any camera": lambda v: (alarm(v["CAM1"]) or alarm(v["CAM2"]))
        and (says_fall(v["CAM1"]) or says_fall(v["CAM2"])),
        "Checkers only (no VideoMAE), CAM2": lambda v: says_fall(v["CAM2"]),
        "Checkers only (no VideoMAE), both cameras": lambda v: says_fall(v["CAM1"]) or says_fall(v["CAM2"]),
    }
    n = Counter(v["kind"] for v in ok.values())
    print(f"{'rule':56} {'falls caught':>14} {'non-falls alerted':>18}")
    for name, f in rules.items():
        hit = Counter(v["kind"] for v in ok.values() if f(v))
        print(f"{name:56} {hit['fall']:>5}/{n['fall']:<8} {hit['other']:>6}/{n['other']}")
    print("\nper class, room rule:")
    room = rules["Alert, room: either alarms, any checker on any camera"]
    for cls in FALLS + OTHER:
        vs = [v for v in ok.values() if v["cls"] == cls]
        print(f"  {cls:18} {sum(map(room, vs))}/{len(vs)}")
    only2 = [p for p, v in ok.items() if v["kind"] == "fall" and room(v) and not rules["Alert, CAM1 alone (alarm + its checkers)"](v)]
    print(f"\nfalls the room catches that CAM1 alone misses: {len(only2)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["frames", "videomae", "report"])
    ap.add_argument("--out", type=Path, default=C["out"])
    ap.add_argument("--videomae", default=VIDEOMAE)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"frames": stage_frames, "videomae": stage_videomae, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
