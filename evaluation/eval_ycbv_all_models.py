#!/usr/bin/env python3
"""
Evaluate three conditions on 1000 random YCBV samples, recording per-sample L2.
  1. Base model (no adapter, non-CoT format) — record result even on parse failure
  2. v5 fine-tuned (LoRA adapter, CoT format)
  3. v5 + HS-MLP correction
  4. v5 + Value-MLP correction

ycbv_full.jsonl  (non-CoT) and ycbv_cot.jsonl (CoT) share the same sample_ids.
We pick 1000 common sample_ids so identical physical samples are tested across all conditions.

Output:
  ycbv_eval_all_models/per_sample.jsonl
  ycbv_eval_all_models/summary.json
"""
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import json, math, random, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))

from correction_mlp.collect_data import (
    extract_json_block, get_10_values_from_json, get_gt_values,
    resolve_image, find_number_char_spans, char_spans_to_token_indices,
)
from correction_mlp.model import CorrectionMLP
from correction_mlp.value_mlp import ValueCorrectionMLP

# ── config ────────────────────────────────────────────────────────────────────
YCBV_FULL    = PROJECT / "output_bop_valid_3000plus/annotations/ycbv_full.jsonl"
YCBV_COT     = PROJECT / "output_bop_valid_3000plus/annotations/ycbv_cot.jsonl"
ADAPTER      = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v5/adapter"
HS_CKPT_DIR  = PROJECT / "correction_mlp/checkpoints"
VAL_CKPT_DIR = PROJECT / "correction_mlp/checkpoints_value"
OUT_DIR      = PROJECT / "ycbv_eval_all_models"
MAX_SAMPLES  = 1000
SEED         = 42
MAX_NEW_TOKENS = 512

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── metric helpers ────────────────────────────────────────────────────────────
def vec_l2(p, g):
    return math.sqrt(sum((p[j]-g[j])**2 for j in [6,7,8]))

def dist_mae(p, g):
    return abs(p[9] - g[9])

def all10_rmse(p, g):
    return math.sqrt(sum((a-b)**2 for a,b in zip(p,g)) / 10)

def stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    return {"mean": float(np.mean(v)), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "n": len(v)}

def load_norm_stats(ckpt_dir):
    d = json.loads((ckpt_dir / "norm_stats.json").read_text())
    return (torch.tensor(d["mean"], dtype=torch.float32),
            torch.tensor(d["std"],  dtype=torch.float32))

# ── select 1000 matched samples ───────────────────────────────────────────────
print("Loading YCBV jsonl files...", flush=True)
full_by_id = {}
for line in YCBV_FULL.read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        full_by_id[r["sample_id"]] = r

cot_by_id = {}
for line in YCBV_COT.read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        cot_by_id[r["sample_id"]] = r

common_ids = sorted(set(full_by_id) & set(cot_by_id))
random.seed(SEED)
selected = random.sample(common_ids, min(MAX_SAMPLES, len(common_ids)))
print(f"  Selected {len(selected)} samples (pool={len(common_ids)})", flush=True)

# ── per-sample record dict ────────────────────────────────────────────────────
records = [{"sample_id": sid} for sid in selected]

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1: Base model — no adapter, non-CoT format
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60, flush=True)
print("PHASE 1: Base model (no adapter, non-CoT)", flush=True)

model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
    use_gradient_checkpointing=False,
)
FastVisionModel.for_inference(model)
model.eval()
print("  Base model loaded.", flush=True)

base_l2_list, base_dist_list, base_rmse_list = [], [], []
base_parse_ok = 0

for i, (sid, rec) in enumerate(zip(selected, records)):
    row = full_by_id[sid]
    gt_vals = get_gt_values(row)
    img_path = resolve_image(PROJECT, row["image_rel_path"])

    rec["base_vec_l2"]     = None
    rec["base_dist_mae"]   = None
    rec["base_all10_rmse"] = None
    rec["base_parse_ok"]   = False

    if gt_vals is None or img_path is None:
        continue
    try:
        image = Image.open(img_path).convert("RGB")
    except Exception:
        continue

    messages = [{"role": "user", "content": [
        {"type": "text",  "text": row["question"]},
        {"type": "image", "image": image},
    ]}]
    text_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text=[text_prompt], images=[image],
                       return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False)
    response = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

    pred_json, _, _ = extract_json_block(response)
    if pred_json is not None:
        pred_vals = get_10_values_from_json(pred_json)
        if pred_vals is not None:
            l2 = vec_l2(pred_vals, gt_vals)
            dm = dist_mae(pred_vals, gt_vals)
            rm = all10_rmse(pred_vals, gt_vals)
            rec["base_vec_l2"]     = l2
            rec["base_dist_mae"]   = dm
            rec["base_all10_rmse"] = rm
            rec["base_parse_ok"]   = True
            base_l2_list.append(l2)
            base_dist_list.append(dm)
            base_rmse_list.append(rm)
            base_parse_ok += 1

    if (i+1) % 100 == 0:
        n = len(base_l2_list)
        msg = (f"  [{i+1}/{len(selected)}] parsed={n} "
               f"vec_l2={np.mean(base_l2_list)*100:.2f}cm "
               f"dist={np.mean(base_dist_list)*100:.2f}cm") if n else \
              f"  [{i+1}/{len(selected)}] parsed=0"
        print(msg, flush=True)

print(f"\nBase done: {base_parse_ok}/{len(selected)} parsed", flush=True)
if base_l2_list:
    print(f"  vec_l2 mean={np.mean(base_l2_list)*100:.2f}cm  "
          f"dist_mae mean={np.mean(base_dist_list)*100:.2f}cm", flush=True)

del model
torch.cuda.empty_cache()

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2: v5 fine-tuned + HS-MLP + Value-MLP
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60, flush=True)
print("PHASE 2: v5 fine-tuned + MLP corrections (CoT)", flush=True)

# load v5
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
    use_gradient_checkpointing=False,
)
model = PeftModel.from_pretrained(model, str(ADAPTER))
FastVisionModel.for_inference(model)
model.eval()
print("  v5 model loaded.", flush=True)

# load HS-MLP (CPU — moved to CUDA when needed)
hs_norm_mean, hs_norm_std = load_norm_stats(HS_CKPT_DIR)
hs_mlp = CorrectionMLP()
hs_mlp.load_state_dict(torch.load(HS_CKPT_DIR / "best.pt", map_location="cpu"))
hs_mlp.eval()
print("  HS-MLP loaded.", flush=True)

# load Value-MLP (CPU)
val_norm_mean, val_norm_std = load_norm_stats(VAL_CKPT_DIR)
val_mlp = ValueCorrectionMLP()
val_mlp.load_state_dict(torch.load(VAL_CKPT_DIR / "best.pt", map_location="cpu"))
val_mlp.eval()
print("  Value-MLP loaded.", flush=True)

last_layer = model.base_model.model.language_model.layers[-1]

v5_l2_list, v5_dist_list, v5_rmse_list = [], [], []
hs_l2_list, hs_dist_list, hs_rmse_list = [], [], []
vm_l2_list, vm_dist_list, vm_rmse_list = [], [], []
v5_parse_ok = 0

for i, (sid, rec) in enumerate(zip(selected, records)):
    row = cot_by_id[sid]
    gt_vals = get_gt_values(row)
    img_path = resolve_image(PROJECT, row["image_rel_path"])

    rec["v5_vec_l2"]     = None
    rec["v5_dist_mae"]   = None
    rec["v5_all10_rmse"] = None
    rec["hs_vec_l2"]     = None
    rec["hs_dist_mae"]   = None
    rec["vmlp_vec_l2"]   = None
    rec["vmlp_dist_mae"] = None

    if gt_vals is None or img_path is None:
        continue
    try:
        image = Image.open(img_path).convert("RGB")
    except Exception:
        continue

    messages = [{"role": "user", "content": [
        {"type": "text",  "text": row["question"]},
        {"type": "image", "image": image},
    ]}]
    text_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text=[text_prompt], images=[image],
                       return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    # generate + capture hidden states
    captured_hs = []
    def _hook(module, inp, out):
        hs_out = out[0] if isinstance(out, tuple) else out
        if hs_out is not None:
            captured_hs.append(hs_out[:, -1, :].detach().cpu().float())

    handle = last_layer.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                     do_sample=False)
    finally:
        handle.remove()

    response = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

    pred_json, json_start, _ = extract_json_block(response)
    if pred_json is None:
        continue
    pred_vals = get_10_values_from_json(pred_json)
    if pred_vals is None:
        continue

    # v5 raw metrics
    l2 = vec_l2(pred_vals, gt_vals)
    dm = dist_mae(pred_vals, gt_vals)
    rm = all10_rmse(pred_vals, gt_vals)
    rec["v5_vec_l2"]     = l2
    rec["v5_dist_mae"]   = dm
    rec["v5_all10_rmse"] = rm
    v5_l2_list.append(l2); v5_dist_list.append(dm); v5_rmse_list.append(rm)
    v5_parse_ok += 1

    # Value-MLP: normalize input, run MLP, denormalize output
    try:
        pv = torch.tensor(pred_vals, dtype=torch.float32)
        pv_norm = (pv - val_norm_mean) / val_norm_std
        with torch.no_grad():
            cv_norm = val_mlp(pv_norm.unsqueeze(0))[0]
        cv = (cv_norm * val_norm_std + val_norm_mean).tolist()
        rec["vmlp_vec_l2"]   = vec_l2(cv, gt_vals)
        rec["vmlp_dist_mae"] = dist_mae(cv, gt_vals)
        vm_l2_list.append(rec["vmlp_vec_l2"])
        vm_dist_list.append(rec["vmlp_dist_mae"])
        vm_rmse_list.append(all10_rmse(cv, gt_vals))
    except Exception:
        pass

    # HS-MLP: raw hidden states in, normalized output, denormalize
    try:
        resp_enc = tokenizer(
            text=response, return_offsets_mapping=True,
            return_tensors="pt", add_special_tokens=False,
        )
        offsets = resp_enc["offset_mapping"][0]
        char_spans = find_number_char_spans(response, json_start, pred_vals)
        if char_spans is None:
            raise ValueError("char spans failed")
        token_groups = char_spans_to_token_indices(char_spans, offsets, 0)
        if any(len(g) == 0 for g in token_groups):
            raise ValueError("empty token group")
        if not captured_hs:
            raise ValueError("no hidden states")

        gen_hs_t = torch.cat(captured_hs, dim=0)  # (gen_len, 4096)
        group_vecs = []
        for group in token_groups:
            gt_ = torch.tensor(group, dtype=torch.long)
            gt_ = gt_[gt_ < gen_hs_t.shape[0]]
            if len(gt_) == 0:
                raise ValueError("group out of range")
            group_vecs.append(gen_hs_t[gt_].mean(0))
        if len(group_vecs) != 10:
            raise ValueError(f"only {len(group_vecs)} groups")

        hs = torch.stack(group_vecs, dim=0).unsqueeze(0)  # (1, 10, 4096) — raw, no norm
        with torch.no_grad():
            corrected_norm = hs_mlp(hs)[0]               # (10,) in value-normalized space
        corrected_vals = (corrected_norm * hs_norm_std + hs_norm_mean).tolist()

        rec["hs_vec_l2"]   = vec_l2(corrected_vals, gt_vals)
        rec["hs_dist_mae"] = dist_mae(corrected_vals, gt_vals)
        hs_l2_list.append(rec["hs_vec_l2"])
        hs_dist_list.append(rec["hs_dist_mae"])
        hs_rmse_list.append(all10_rmse(corrected_vals, gt_vals))
    except Exception:
        pass

    if (i+1) % 100 == 0:
        n = len(v5_l2_list)
        print(f"  [{i+1}/{len(selected)}] parsed={n} "
              f"v5={np.mean(v5_l2_list)*100:.2f}cm "
              f"hs={np.mean(hs_l2_list)*100:.2f}cm({len(hs_l2_list)}) "
              f"vm={np.mean(vm_l2_list)*100:.2f}cm({len(vm_l2_list)})",
              flush=True)

print(f"\nv5 done: {v5_parse_ok}/{len(selected)} parsed", flush=True)
if v5_l2_list:
    print(f"  v5  vec_l2 mean={np.mean(v5_l2_list)*100:.2f}cm", flush=True)
if hs_l2_list:
    print(f"  HS  vec_l2 mean={np.mean(hs_l2_list)*100:.2f}cm  n={len(hs_l2_list)}", flush=True)
if vm_l2_list:
    print(f"  VM  vec_l2 mean={np.mean(vm_l2_list)*100:.2f}cm  n={len(vm_l2_list)}", flush=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Save results
# ═══════════════════════════════════════════════════════════════════════════════
per_sample_path = OUT_DIR / "per_sample.jsonl"
with open(per_sample_path, "w") as f:
    for rec in records:
        f.write(json.dumps(rec) + "\n")
print(f"\nPer-sample saved: {per_sample_path}", flush=True)

summary = {
    "n_selected":  len(selected),
    "base_model": {
        "parse_ok":     base_parse_ok,
        "vector_l2_m":  stats(base_l2_list),
        "distance_mae": stats(base_dist_list),
        "all10_rmse":   stats(base_rmse_list),
    },
    "v5_raw": {
        "parse_ok":     v5_parse_ok,
        "vector_l2_m":  stats(v5_l2_list),
        "distance_mae": stats(v5_dist_list),
        "all10_rmse":   stats(v5_rmse_list),
    },
    "v5_hs_mlp": {
        "n":            len(hs_l2_list),
        "vector_l2_m":  stats(hs_l2_list),
        "distance_mae": stats(hs_dist_list),
        "all10_rmse":   stats(hs_rmse_list),
    },
    "v5_value_mlp": {
        "n":            len(vm_l2_list),
        "vector_l2_m":  stats(vm_l2_list),
        "distance_mae": stats(vm_dist_list),
        "all10_rmse":   stats(vm_rmse_list),
    },
}
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

W = 72
print(f"\n{'='*W}")
print(f"{'Metric':<24} {'Base':>10} {'v5 raw':>10} {'v5+HS':>10} {'v5+Val':>10}")
print(f"{'='*W}")
def cm(x): return f"{x*100:.2f}cm" if x is not None else "N/A"
for key, label in [("vector_l2_m","Vector L2"),("distance_mae","Dist MAE"),("all10_rmse","RMSE-10")]:
    b = summary["base_model"][key]["mean"]
    v = summary["v5_raw"][key]["mean"]
    h = summary["v5_hs_mlp"][key]["mean"]
    m = summary["v5_value_mlp"][key]["mean"]
    print(f"  {label:<22} {cm(b):>10} {cm(v):>10} {cm(h):>10} {cm(m):>10}")
print(f"{'='*W}")
print(f"  Parsed:  base={base_parse_ok}/{len(selected)}  v5={v5_parse_ok}/{len(selected)}")
print(f"\nSummary: {OUT_DIR}/summary.json", flush=True)
