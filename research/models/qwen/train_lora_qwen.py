"""LoRA fine-tuning of Qwen2-VL-7B-Instruct for fall / no_fall: a port of group12/train_lora.py.

Same prompt (gemma_binary_scoring, imported read-only), same target: the assistant turn starts with
{"verdict": "  and the loss is cross-entropy on the label tokens ("fall" or "no_fall") that follow, i.e.
exactly what run_probs_qwen.py scores. Evaluate with  run_probs_qwen.py --adapter <out>/adapter.

Only the language model gets LoRA (attention + MLP projections); the vision tower stays frozen.
The base model is never written to: only the small adapter is saved under --out.
Resumable: every --save-every optimizer steps the adapter, optimizer and position go to <out>/checkpoint.
Single GPU.

--reasons <jsonl> (gemma/make_reasons.py, the same file as the Gemma reasons adapter): the answer continues with the
clip's evidence sentence and occlusion flag, {"verdict": "fall", "evidence": "...", "occlusion_flag": false}<|im_end|>,
and the loss adds --reason-weight x (mean cross-entropy over those extra tokens) to the unchanged label loss, as in
gemma/train_lora.py. Clips without a reason keep the label-only loss.

--evidence-first (needs --reasons): the answer is {"evidence": "...", "verdict": "fall", "occlusion_flag": false}<|im_end|>
with the evidence-first instruction of app/qwen_scoring.py, so the verdict is predicted AFTER the model has described
the clip. Loss: cross-entropy on the label tokens + --reason-weight x mean cross-entropy on all other answer tokens.
Score such an adapter with QwenScorer(..., evidence_first=True) (verify_qwen.py --evidence-first).

    python train_lora_qwen.py --out ~/qwen/lora/r16 --max-steps 5      # feasibility test
    python train_lora_qwen.py --out ~/qwen/lora/r16
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import torch
sys.path.insert(0, next(str(d) for p in Path(__file__).resolve().parents for d in (p, p / "research") if (d / "settings.py").is_file()))
import settings as S  # noqa: E402  research/config.yaml
C = S.args("train_lora_qwen")

GROUP = str(S.path("group"))
sys.dont_write_bytecode = True                                 # never create __pycache__ inside group12
sys.path.insert(0, GROUP)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gemma"))  # in the repo: research/models/gemma/ (same prompt files)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "app"))  # qwen_scoring.py: evidence-first prompt
import gemma_binary_scoring as gs  # noqa: E402
import qwen_scoring as qsc  # noqa: E402

TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_clips(manifest, k, datasets, reasons=None):
    idx = [round(j * 31 / (k - 1)) for j in range(k)]
    clips = []
    for line in open(manifest):
        e = json.loads(line)
        if e["dataset"] not in datasets:
            continue
        target = "fall" if e["label_name"] in gs.POSITIVE_GOLD else "no_fall"
        for cam, v in e["cams"].items():
            r = (reasons or {}).get(f"{e['event_id']}#cam{cam}")
            clips.append({"event_id": e["event_id"], "dataset": e["dataset"], "cam": cam,
                          "frames": [v["frames"][i] for i in idx], "target": target,
                          "reason": r if r and r.get("evidence") else None})
    return clips


class ClipDataset(torch.utils.data.Dataset):
    """Builds the full token sequence prompt + prefix + label, on CPU workers."""

    def __init__(self, clips, processor, plan, pre, evidence_first=False):
        self.clips, self.processor, self.plan, self.pre = clips, processor, plan, pre
        self.evidence_first = evidence_first
        self.tok = processor.tokenizer
        self.eot = self.tok.convert_tokens_to_ids("<|im_end|>")

    def rest_tokens(self, c):
        """Tokens of the answer after the label: '", "evidence": "...", "occlusion_flag": x}<|im_end|>'.
        The label tokens stay exactly those that run_probs_qwen.py scores; [] if the tokenizer would merge them."""
        r = c.get("reason")
        if not r:
            return []
        ev = json.dumps(r["evidence"])[1:-1]  # JSON-escaped, without the outer quotes
        tail = f'", "evidence": "{ev}", "occlusion_flag": {"true" if r["occlusion_flag"] else "false"}}}'
        full = self.tok.encode(gs.PREFIX + c["target"] + tail, add_special_tokens=False)
        head = self.pre + self.plan[c["target"]]
        if full[:len(head)] != head:
            return []
        return full[len(head):] + [self.eot]

    def __len__(self):
        return len(self.clips)

    def ef_tokens(self, c):
        """Evidence-first answer tokens and where the label tokens are in them: (ids, label_start, label_len)."""
        r = c.get("reason") or {"evidence": "", "occlusion_flag": False}
        head = qsc.EF_PREFIX + json.dumps(r["evidence"])[1:-1] + qsc.VERDICT_KEY
        h = self.tok.encode(head, add_special_tokens=False)
        lab = self.tok.encode(head + c["target"], add_special_tokens=False)
        tail = f'", "occlusion_flag": {"true" if r["occlusion_flag"] else "false"}}}'
        full = self.tok.encode(head + c["target"] + tail, add_special_tokens=False)
        assert full[:len(lab)] == lab and lab[:len(h)] == h, c["event_id"]
        return full + [self.eot], len(h), len(lab) - len(h)

    def __getitem__(self, i):
        c = self.clips[i]
        if self.evidence_first:
            inp = self.processor.apply_chat_template(qsc.messages(c["frames"], True), add_generation_prompt=True,
                                                     tokenize=True, return_dict=True, return_tensors="pt")
            ids, ls, ln = self.ef_tokens(c)
            extra = torch.tensor([ids])
            out = {"input_ids": torch.cat([inp["input_ids"], extra], 1), "pixel_values": inp["pixel_values"],
                   "image_grid_thw": inp["image_grid_thw"], "n_extra": len(ids), "label_start": ls, "label_len": ln}
            for k, v in inp.items():
                if "token_type_ids" in k:
                    out[k] = torch.cat([v, torch.zeros_like(extra, dtype=v.dtype)], 1)
            return out
        inp = self.processor.apply_chat_template(gs.messages_for(c["frames"]), add_generation_prompt=True,
                                                 tokenize=True, return_dict=True, return_tensors="pt")
        rest = self.rest_tokens(c)
        extra = torch.tensor([self.pre + self.plan[c["target"]] + rest])
        out = {"input_ids": torch.cat([inp["input_ids"], extra], 1), "pixel_values": inp["pixel_values"],
               "image_grid_thw": inp["image_grid_thw"], "n_label": len(self.plan[c["target"]]), "n_rest": len(rest)}
        for k, v in inp.items():                               # mm_token_type_ids (M-RoPE): text = 0 for appended tokens
            if "token_type_ids" in k:
                out[k] = torch.cat([v, torch.zeros_like(extra, dtype=v.dtype)], 1)
        return out


def label_loss(model, batch, device, reason_weight=0.5):
    """Cross-entropy on the label tokens, plus reason_weight x mean cross-entropy on the reason tokens (if any)."""
    ids = batch["input_ids"].to(device)
    if "n_extra" in batch:  # evidence first: label tokens sit inside the answer
        e, ls, ln = batch["n_extra"], batch["label_start"], batch["label_len"]
        kw = {k: v.to(device) for k, v in batch.items() if "token_type_ids" in k}
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       pixel_values=batch["pixel_values"].to(device, torch.bfloat16),
                       image_grid_thw=batch["image_grid_thw"].to(device), logits_to_keep=e + 1, **kw).logits[0, :e].float()
        ce = torch.nn.functional.cross_entropy(logits, ids[0, -e:], reduction="none")
        is_label = torch.zeros(e, dtype=torch.bool, device=device)
        is_label[ls:ls + ln] = True
        return ce[is_label].mean() + reason_weight * ce[~is_label].mean()
    n, m = batch["n_label"], batch.get("n_rest", 0)
    kw = {k: v.to(device) for k, v in batch.items() if "token_type_ids" in k}
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=batch["pixel_values"].to(device, torch.bfloat16),
                   image_grid_thw=batch["image_grid_thw"].to(device), logits_to_keep=n + m + 1, **kw).logits[0, :n + m].float()
    targets = ids[0, -(n + m):]                                    # position t predicts token t+1
    loss = torch.nn.functional.cross_entropy(logits[:n], targets[:n])
    if m:
        loss = loss + reason_weight * torch.nn.functional.cross_entropy(logits[n:], targets[n:])
    return loss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=Path(GROUP) / "splits" / "frames32_train.jsonl")
    ap.add_argument("--datasets", default=C["datasets"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=C["model"])
    ap.add_argument("--k", type=int, default=C["k"], help="frames per clip (must match evaluation)")
    ap.add_argument("--rank", type=int, default=C["rank"])
    ap.add_argument("--alpha", type=int, default=C["alpha"])
    ap.add_argument("--dropout", type=float, default=C["dropout"])
    ap.add_argument("--lr", type=float, default=C["lr"])
    ap.add_argument("--epochs", type=float, default=C["epochs"])
    ap.add_argument("--grad-accum", type=int, default=C["grad_accum"])
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (feasibility test)")
    ap.add_argument("--save-every", type=int, default=C["save_every"], help="optimizer steps between checkpoints")
    ap.add_argument("--workers", type=int, default=C["workers"])
    ap.add_argument("--max-pixels", type=int, default=C["max_pixels"], help="cap on pixels per frame (must match evaluation)")
    ap.add_argument("--seed", type=int, default=C["seed"])
    ap.add_argument("--reasons", type=Path, help="gemma/make_reasons.py output: also train the evidence sentence")
    ap.add_argument("--reason-weight", type=float, default=C["reason_weight"])
    ap.add_argument("--evidence-first", action="store_true", help="answer = evidence, then verdict (see above)")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "checkpoint"
    torch.manual_seed(args.seed)

    reasons = {json.loads(l)["clip_id"]: json.loads(l) for l in open(args.reasons)} if args.reasons else None
    clips = load_clips(args.train, args.k, set(args.datasets.split(",")), reasons)
    random.Random(args.seed).shuffle(clips)
    total_steps = math.ceil(len(clips) * args.epochs / args.grad_accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    n_micro = total_steps * args.grad_accum
    n_pos = sum(c["target"] == "fall" for c in clips)
    print(f"train clips {len(clips)} ({n_pos} fall, {len(clips) - n_pos} no_fall) from {args.datasets}, "
          f"{total_steps} optimizer steps x {args.grad_accum} clips"
          + (f", {sum(c['reason'] is not None for c in clips)} with a reason" if reasons else ""), flush=True)

    processor = AutoProcessor.from_pretrained(args.model)
    processor.image_processor.size["longest_edge"] = args.max_pixels
    pre, plan, bad = gs.label_plan(processor.tokenizer)
    assert not bad, bad

    model = Qwen2VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if (ckpt / "adapter").exists():
        model = PeftModel.from_pretrained(model, ckpt / "adapter", is_trainable=True)
        state = json.loads((ckpt / "state.json").read_text())
    else:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                                 target_modules=TARGETS, task_type="CAUSAL_LM"))
        state = {"step": 0, "micro": 0, "losses": []}
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    if (ckpt / "optimizer.pt").exists():
        sd = torch.load(ckpt / "optimizer.pt", weights_only=False, map_location="cuda:0")
        opt.load_state_dict(sd["opt"]); sched.load_state_dict(sd["sched"])
        print(f"resumed at step {state['step']}", flush=True)

    (args.out / "config.json").write_text(json.dumps(
        {**vars(args), "out": str(args.out), "train": str(args.train), "targets": TARGETS,
         "n_clips": len(clips), "total_steps": total_steps,
         "reasons": str(args.reasons) if args.reasons else None}, indent=1))

    order = [clips[i % len(clips)] for i in range(n_micro)][state["micro"]:]
    loader = torch.utils.data.DataLoader(ClipDataset(order, processor, plan, pre, args.evidence_first), batch_size=None,
                                         shuffle=False, num_workers=args.workers, prefetch_factor=2)

    def save(dest):
        model.save_pretrained(dest / "adapter")
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, dest / "optimizer.pt")
        (dest / "state.json").write_text(json.dumps(state))

    model.train()
    device = torch.device("cuda", 0)
    t0, acc_loss, run_steps, n_local = time.time(), 0.0, 0, 0
    torch.cuda.reset_peak_memory_stats()
    for batch in loader:
        if state["step"] >= total_steps:
            break
        loss = label_loss(model, batch, device, args.reason_weight) / args.grad_accum
        loss.backward()
        acc_loss += loss.item()
        n_local += 1
        if n_local % args.grad_accum:
            continue
        state["micro"] += args.grad_accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        state["step"] += 1
        state["losses"].append(round(acc_loss, 4))
        run_steps += 1
        print(f"step {state['step']}/{total_steps} loss {acc_loss:.4f} lr {sched.get_last_lr()[0]:.2e} | "
              f"{(time.time() - t0) / run_steps:.1f}s/step | peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        acc_loss = 0.0
        if state["step"] % args.save_every == 0:
            ckpt.mkdir(exist_ok=True)
            save(ckpt)

    model.save_pretrained(args.out / "adapter")
    (args.out / "losses.json").write_text(json.dumps(state["losses"]))
    print(f"done: {state['step']} steps, adapter saved to {args.out / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
