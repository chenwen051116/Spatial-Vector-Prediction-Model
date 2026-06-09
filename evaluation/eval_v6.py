#!/usr/bin/env python3
"""Evaluate v6 fine-tuned model on the held-out real_dataset_v6_val.jsonl."""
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

from correction_mlp.collect_data import extract_json_block, get_10_values_from_json

VAL_JSONL      = PROJECT / "real_dataset_v6_val.jsonl"
V6_ADAPTER     = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"
OUT_DIR        = PROJECT / "eval_v6_results"
MAX_SAMPLES    = 500
SEED           = 42
MAX_NEW_TOKENS = 512

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── metric helpers ─────────────────────────────────────────────────────────────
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

def get_gt(row):
    try:
        v  = row["target_object_1_translation_m"]   # [x,y,z]
        v2 = row["target_object_2_translation_m"]
        vec= row["target_vector_object_1_to_2_m"]
        d  = row["target_distance_m"]
        return v + v2 + vec + [d]   # 10 values
    except Exception:
        return None

def resolve_image(rel_path):
    candidates = [
        PROJECT / rel_path,
        Path(rel_path),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

# ── load val samples ───────────────────────────────────────────────────────────
print(f"Loading val set: {VAL_JSONL}", flush=True)
rows = [json.loads(l) for l in VAL_JSONL.read_text().splitlines() if l.strip()]
print(f"  Total val samples: {len(rows)}", flush=True)

random.seed(SEED)
selected = random.sample(rows, min(MAX_SAMPLES, len(rows)))
print(f"  Evaluating: {len(selected)} samples", flush=True)

# ── load v6 model ──────────────────────────────────────────────────────────────
print("\nLoading v6 model...", flush=True)
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
    use_gradient_checkpointing=False,
)
model = PeftModel.from_pretrained(model, str(V6_ADAPTER))
FastVisionModel.for_inference(model)
model.eval()
print("  v6 model loaded.", flush=True)

# ── evaluate ───────────────────────────────────────────────────────────────────
l2_list, dist_list, rmse_list = [], [], []
parse_ok = 0
records = []

for i, row in enumerate(selected):
    gt_vals  = get_gt(row)
    img_path = resolve_image(row["image_rel_path"])

    rec = {
        "sample_id":   row.get("sample_id", row.get("id")),
        "dataset_name": row.get("dataset_name"),
        "vec_l2":      None,
        "dist_mae":    None,
        "all10_rmse":  None,
        "parse_ok":    False,
    }

    if gt_vals is None or img_path is None:
        records.append(rec)
        continue

    try:
        image = Image.open(img_path).convert("RGB")
    except Exception:
        records.append(rec)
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
            rec.update({"vec_l2": l2, "dist_mae": dm, "all10_rmse": rm, "parse_ok": True})
            l2_list.append(l2); dist_list.append(dm); rmse_list.append(rm)
            parse_ok += 1

    records.append(rec)

    if (i+1) % 50 == 0:
        n = len(l2_list)
        msg = (f"  [{i+1}/{len(selected)}] parsed={n} "
               f"vec_l2={np.mean(l2_list)*100:.2f}cm "
               f"dist_mae={np.mean(dist_list)*100:.2f}cm") if n else \
              f"  [{i+1}/{len(selected)}] parsed=0"
        print(msg, flush=True)

# ── results ────────────────────────────────────────────────────────────────────
summary = {
    "model": "v6",
    "val_jsonl": str(VAL_JSONL),
    "n_evaluated": len(selected),
    "n_parsed": parse_ok,
    "vec_l2_m":    stats(l2_list),
    "dist_mae_m":  stats(dist_list),
    "all10_rmse_m": stats(rmse_list),
}

(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
(OUT_DIR / "per_sample.jsonl").write_text(
    "\n".join(json.dumps(r) for r in records) + "\n")

print("\n" + "="*55, flush=True)
print("  v6 EVALUATION RESULTS (real val set)", flush=True)
print("="*55, flush=True)
print(f"  Samples evaluated : {len(selected)}", flush=True)
print(f"  Parse success     : {parse_ok}/{len(selected)}", flush=True)
if l2_list:
    print(f"\n  Vector L2  — mean={np.mean(l2_list)*100:.2f}cm  "
          f"median={np.median(l2_list)*100:.2f}cm  "
          f"p90={np.percentile(l2_list,90)*100:.2f}cm", flush=True)
    print(f"  Dist MAE   — mean={np.mean(dist_list)*100:.2f}cm  "
          f"median={np.median(dist_list)*100:.2f}cm  "
          f"p90={np.percentile(dist_list,90)*100:.2f}cm", flush=True)
    print(f"  All10 RMSE — mean={np.mean(rmse_list)*100:.2f}cm  "
          f"median={np.median(rmse_list)*100:.2f}cm  "
          f"p90={np.percentile(rmse_list,90)*100:.2f}cm", flush=True)
print(f"\n  Saved to: {OUT_DIR}", flush=True)
