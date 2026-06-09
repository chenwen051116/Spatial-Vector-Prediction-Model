#!/usr/bin/env python3
"""Evaluate BASE model (no adapter) on the same 500 val samples as eval_v6.py."""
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

from correction_mlp.collect_data import extract_json_block, get_10_values_from_json

VAL_JSONL      = PROJECT / "real_dataset_v6_val.jsonl"
OUT_DIR        = PROJECT / "eval_v6_results"
MAX_SAMPLES    = 500
SEED           = 42       # same seed → same 500 samples as eval_v6.py
MAX_NEW_TOKENS = 1024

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
        v  = row["target_object_1_translation_m"]
        v2 = row["target_object_2_translation_m"]
        vec= row["target_vector_object_1_to_2_m"]
        d  = row["target_distance_m"]
        return v + v2 + vec + [d]
    except Exception:
        return None

def resolve_image(rel_path):
    for p in [PROJECT / rel_path, Path(rel_path)]:
        if p.exists():
            return p
    return None

# ── load same 500 samples ──────────────────────────────────────────────────────
print(f"Loading val set: {VAL_JSONL}", flush=True)
rows = [json.loads(l) for l in VAL_JSONL.read_text().splitlines() if l.strip()]
random.seed(SEED)
selected = random.sample(rows, min(MAX_SAMPLES, len(rows)))
print(f"  Evaluating {len(selected)} samples (same seed as v6 eval)", flush=True)

# ── load base model ────────────────────────────────────────────────────────────
print("\nLoading base model (no adapter)...", flush=True)
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
    use_gradient_checkpointing=False,
)
FastVisionModel.for_inference(model)
model.eval()
print("  Base model loaded.", flush=True)

# ── evaluate ───────────────────────────────────────────────────────────────────
l2_list, dist_list, rmse_list = [], [], []
parse_ok = 0
records = []

for i, row in enumerate(selected):
    gt_vals  = get_gt(row)
    img_path = resolve_image(row["image_rel_path"])

    rec = {
        "sample_id":    row.get("sample_id", row.get("id")),
        "dataset_name": row.get("dataset_name"),
        "base_vec_l2":      None,
        "base_dist_mae":    None,
        "base_all10_rmse":  None,
        "base_parse_ok":    False,
    }

    if gt_vals is None or img_path is None:
        records.append(rec)
        continue

    try:
        image = Image.open(img_path).convert("RGB")
    except Exception:
        records.append(rec)
        continue

    # Direct question — no CoT, JSON only
    K = row.get("camera_K", [600,0,320,0,600,240,0,0,1])
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    obj1, obj2 = row.get("object_1_name","obj1"), row.get("object_2_name","obj2")
    direct_q = (
        f'Camera intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}. '
        f'Output ONLY a JSON object with no explanation. '
        f'Estimate 3D positions of "{obj1}" and "{obj2}" in the image in camera space (meters). '
        f'Required keys: object_1_name, object_2_name, '
        f'object_1_translation_m (list [x,y,z]), object_2_translation_m (list [x,y,z]), '
        f'vector_object_1_to_2_m (list [x,y,z]), distance_m (float).'
    )

    FEW_SHOT_Q = (
        'Camera intrinsics: fx=600.00, fy=600.00, cx=320.00, cy=240.00. '
        'Output ONLY a JSON object with no explanation. '
        'Estimate 3D positions of "mug" and "bottle" in the image in camera space (meters). '
        'Required keys: object_1_name, object_2_name, '
        'object_1_translation_m (list [x,y,z]), object_2_translation_m (list [x,y,z]), '
        'vector_object_1_to_2_m (list [x,y,z]), distance_m (float).'
    )
    FEW_SHOT_A = (
        '{"object_1_name": "mug", "object_2_name": "bottle", '
        '"object_1_translation_m": [-0.05, 0.02, 0.80], '
        '"object_2_translation_m": [0.10, 0.01, 1.00], '
        '"vector_object_1_to_2_m": [0.15, -0.01, 0.20], '
        '"distance_m": 0.25}'
    )

    messages = [
        {"role": "user", "content": [{"type": "text", "text": FEW_SHOT_Q}]},
        {"role": "assistant", "content": [{"type": "text", "text": FEW_SHOT_A}]},
        {"role": "user", "content": [
            {"type": "text",  "text": direct_q},
            {"type": "image", "image": image},
        ]},
    ]
    text_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    inputs = tokenizer(text=[text_prompt], images=[image],
                       return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False)
    response = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

    pred_vals = None
    pred_json, _, _ = extract_json_block(response)
    if pred_json is not None:
        pred_vals = get_10_values_from_json(pred_json)

    if pred_vals is not None:
        l2 = vec_l2(pred_vals, gt_vals)
        dm = dist_mae(pred_vals, gt_vals)
        rm = all10_rmse(pred_vals, gt_vals)
        rec.update({"base_vec_l2": l2, "base_dist_mae": dm,
                    "base_all10_rmse": rm, "base_parse_ok": True})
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

# ── save ───────────────────────────────────────────────────────────────────────
summary = {
    "model": "base",
    "val_jsonl": str(VAL_JSONL),
    "n_evaluated": len(selected),
    "n_parsed": parse_ok,
    "vec_l2_m":     stats(l2_list),
    "dist_mae_m":   stats(dist_list),
    "all10_rmse_m": stats(rmse_list),
}
(OUT_DIR / "base_summary.json").write_text(json.dumps(summary, indent=2))
(OUT_DIR / "base_per_sample.jsonl").write_text(
    "\n".join(json.dumps(r) for r in records) + "\n")

print("\n" + "="*55, flush=True)
print("  BASE MODEL RESULTS (real val set)", flush=True)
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
