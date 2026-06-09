#!/usr/bin/env python3
"""Evaluate base model (no adapter) on a random sample of v5 train.jsonl."""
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

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))
from correction_mlp.collect_data import (
    extract_json_block, get_10_values_from_json, get_gt_values, resolve_image,
)

JSONL       = PROJECT / "qwen3_vl_spatial/data_v5/train.jsonl"
OUTPUT      = PROJECT / "qwen3_vl_spatial/eval/base_on_v5train/metrics.json"
MAX_SAMPLES = 500
SEED        = 42

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# ── load rows ─────────────────────────────────────────────────────────────
print("Loading rows...", flush=True)
rows = [json.loads(l) for l in JSONL.read_text().splitlines() if l.strip()]
random.seed(SEED)
rows = random.sample(rows, min(MAX_SAMPLES, len(rows)))
print(f"  {len(rows)} samples selected", flush=True)

# ── load base model (no adapter) ──────────────────────────────────────────
print("Loading base model...", flush=True)
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
    use_gradient_checkpointing=False,
)
FastVisionModel.for_inference(model)
model.eval()
print("  Base model loaded (no LoRA adapter).", flush=True)

# ── eval loop ─────────────────────────────────────────────────────────────
vec_l2_errors, dist_errors, all10_errors = [], [], []
parse_failures = 0

for i, row in enumerate(rows):
    img_path = resolve_image(PROJECT, row["image_rel_path"])
    if img_path is None:
        parse_failures += 1; continue
    try:
        image = Image.open(img_path).convert("RGB")
    except Exception:
        parse_failures += 1; continue

    gt_vals = get_gt_values(row)
    if gt_vals is None:
        parse_failures += 1; continue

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
        gen_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    response = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

    pred_json, _, _ = extract_json_block(response)
    if pred_json is None:
        parse_failures += 1; continue
    pred_vals = get_10_values_from_json(pred_json)
    if pred_vals is None:
        parse_failures += 1; continue

    vec_l2  = math.sqrt(sum((pred_vals[j]-gt_vals[j])**2 for j in [6,7,8]))
    dist_ae = abs(pred_vals[9] - gt_vals[9])
    rmse10  = math.sqrt(sum((p-g)**2 for p,g in zip(pred_vals,gt_vals)) / 10)

    vec_l2_errors.append(vec_l2)
    dist_errors.append(dist_ae)
    all10_errors.append(rmse10)

    if (i+1) % 50 == 0:
        n = len(vec_l2_errors)
        print(f"  [{i+1}/{len(rows)}] parsed={n} failures={parse_failures} "
              f"vec_l2={np.mean(vec_l2_errors)*100:.2f}cm "
              f"dist_mae={np.mean(dist_errors)*100:.2f}cm", flush=True)

# ── results ───────────────────────────────────────────────────────────────
def stats(v):
    if not v: return {"mean": None, "median": None, "p90": None}
    return {"mean": float(np.mean(v)), "median": float(np.median(v)),
            "p90":  float(np.percentile(v, 90))}

metrics = {
    "description": "Base model (no adapter) on v5 train.jsonl random 500",
    "total_samples":  len(rows),
    "parse_failures": parse_failures,
    "parsed_samples": len(vec_l2_errors),
    "vector_l2_m":    stats(vec_l2_errors),
    "distance_mae_m": stats(dist_errors),
    "all10_rmse_m":   stats(all10_errors),
}
OUTPUT.write_text(json.dumps(metrics, indent=2))

W = 64
print(f"\n{'='*W}")
print(f"  Base model on v5 training set ({len(vec_l2_errors)}/{len(rows)} parsed)")
print(f"{'='*W}")
print(f"  Vector L2   mean={metrics['vector_l2_m']['mean']*100:.2f}cm  "
      f"median={metrics['vector_l2_m']['median']*100:.2f}cm  "
      f"p90={metrics['vector_l2_m']['p90']*100:.2f}cm")
print(f"  Dist MAE    mean={metrics['distance_mae_m']['mean']*100:.2f}cm  "
      f"median={metrics['distance_mae_m']['median']*100:.2f}cm")
print(f"  All-10 RMSE mean={metrics['all10_rmse_m']['mean']*100:.2f}cm  "
      f"median={metrics['all10_rmse_m']['median']*100:.2f}cm")
print(f"{'='*W}")
print(f"  Results saved: {OUTPUT}", flush=True)
