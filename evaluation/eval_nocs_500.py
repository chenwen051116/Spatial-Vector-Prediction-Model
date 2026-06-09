#!/usr/bin/env python3
"""500-sample NOCS evaluation: v6 vs base model."""
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import json, math, random, sys
from pathlib import Path

import gc
import numpy as np
import torch
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

PROJECT    = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
EXPANSION  = Path(os.environ.get("SVP_DATA", str(Path(__file__).resolve().parent.parent / "datasets")))
V6_ADAPTER = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"
NOCS_JSONL = PROJECT / "data_nocs_combined/nocs_combined.jsonl"
OUT_DIR    = PROJECT / "eval_nocs_500_results"
N          = 500
SEED       = 42
MAX_NEW_TOKENS = 512
LOG_EVERY  = 50

OUT_DIR.mkdir(parents=True, exist_ok=True)
random.seed(SEED)

sys.path.insert(0, str(PROJECT))
from correction_mlp.collect_data import extract_json_block, get_10_values_from_json

def vec_l2(pred, gt):
    return math.sqrt(sum((pred[i]-gt[i])**2 for i in [6,7,8]))

def dist_mae(pred, gt):
    return abs(pred[9]-gt[9])

def percentile(vals, p):
    return float(np.percentile(vals, p)) * 100

# ── load samples ────────────────────────────────────────────────────────────────
print(f"Loading {N} NOCS samples (seed={SEED})...", flush=True)
rows = []
with open(NOCS_JSONL) as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

rng = random.Random(SEED)
selected = rng.sample(rows, min(N, len(rows)))

samples = []
for d in selected:
    img_path = None
    for cand in [PROJECT / d.get("image_rel_path",""),
                 Path(d.get("source_image_path","")),
                 EXPANSION / d.get("image_rel_path","")]:
        if cand and Path(cand).exists():
            img_path = Path(cand)
            break
    if img_path is None:
        continue
    K = d.get("camera_K", [600,0,320,0,600,240,0,0,1])
    gt = (list(d["target_object_1_translation_m"]) +
          list(d["target_object_2_translation_m"]) +
          list(d["target_vector_object_1_to_2_m"]) +
          [float(d["target_distance_m"])])
    samples.append({
        "img_path": img_path,
        "obj1": d["object_1_name"],
        "obj2": d["object_2_name"],
        "fx": K[0], "fy": K[4], "cx": K[2], "cy": K[5],
        "gt": gt,
        "id": d.get("id", 0),
    })

print(f"  Loaded {len(samples)} valid samples", flush=True)

# ── question builders ──────────────────────────────────────────────────────────
def v6_question(s):
    return (
        f"Camera intrinsics: fx={s['fx']:.2f}, fy={s['fy']:.2f}, "
        f"cx={s['cx']:.2f}, cy={s['cy']:.2f}. "
        f"Think step by step: identify both objects in the image, estimate their "
        f"3D positions in camera space using visual depth cues and the camera "
        f"intrinsics, then compute the spatial vector from \"{s['obj1']}\" "
        f"to \"{s['obj2']}\". Return your reasoning followed by a JSON object "
        f"with keys: object_1_name, object_2_name, object_1_translation_m, "
        f"object_2_translation_m, vector_object_1_to_2_m, distance_m."
    )

FEW_SHOT_Q = (
    "Camera intrinsics: fx=600.00, fy=600.00, cx=320.00, cy=240.00. "
    "Output ONLY a JSON object with no explanation. "
    "Estimate 3D positions of \"mug\" and \"bottle\" in the image in camera space (meters). "
    "Required keys: object_1_name, object_2_name, "
    "object_1_translation_m (list [x,y,z]), object_2_translation_m (list [x,y,z]), "
    "vector_object_1_to_2_m (list [x,y,z]), distance_m (float)."
)
FEW_SHOT_A = (
    '{"object_1_name": "mug", "object_2_name": "bottle", '
    '"object_1_translation_m": [-0.05, 0.02, 0.80], '
    '"object_2_translation_m": [0.10, 0.01, 1.00], '
    '"vector_object_1_to_2_m": [0.15, -0.01, 0.20], '
    '"distance_m": 0.25}'
)

def base_question(s):
    return (
        f"Camera intrinsics: fx={s['fx']:.2f}, fy={s['fy']:.2f}, "
        f"cx={s['cx']:.2f}, cy={s['cy']:.2f}. "
        f"Output ONLY a JSON object with no explanation. "
        f"Estimate 3D positions of \"{s['obj1']}\" and \"{s['obj2']}\" in the image "
        f"in camera space (meters). "
        f"Required keys: object_1_name, object_2_name, "
        f"object_1_translation_m (list [x,y,z]), object_2_translation_m (list [x,y,z]), "
        f"vector_object_1_to_2_m (list [x,y,z]), distance_m (float)."
    )

# ── inference ──────────────────────────────────────────────────────────────────
def run_inference(model, tokenizer, image, messages, enable_thinking=True):
    text_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer(text=[text_prompt], images=[image],
                       return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

def eval_sample(model, tokenizer, s, model_type):
    image = Image.open(s["img_path"]).convert("RGB")
    if model_type == "v6":
        messages = [{"role": "user", "content": [
            {"type": "text", "text": v6_question(s)},
            {"type": "image", "image": image},
        ]}]
        response = run_inference(model, tokenizer, image, messages, enable_thinking=True)
    else:
        messages = [
            {"role": "user",      "content": [{"type": "text", "text": FEW_SHOT_Q}]},
            {"role": "assistant", "content": [{"type": "text", "text": FEW_SHOT_A}]},
            {"role": "user",      "content": [
                {"type": "text",  "text": base_question(s)},
                {"type": "image", "image": image},
            ]},
        ]
        response = run_inference(model, tokenizer, image, messages, enable_thinking=False)

    pred_json, _, _ = extract_json_block(response)
    if pred_json is None:
        return None, None
    pred_vals = get_10_values_from_json(pred_json)
    if pred_vals is None:
        return None, None
    return vec_l2(pred_vals, s["gt"]), dist_mae(pred_vals, s["gt"])

def print_stats(label, l2_vals, dist_vals, parsed, total):
    arr = np.array(l2_vals) * 100
    print(f"\n{'='*55}", flush=True)
    print(f"  {label} — NOCS 500-sample results", flush=True)
    print(f"{'='*55}", flush=True)
    print(f"  Parsed        : {parsed}/{total}", flush=True)
    print(f"  Vec L2  mean  : {arr.mean():.2f} cm", flush=True)
    print(f"  Vec L2  median: {np.median(arr):.2f} cm", flush=True)
    print(f"  Vec L2  p90   : {np.percentile(arr,90):.2f} cm", flush=True)
    if dist_vals:
        da = np.array(dist_vals) * 100
        print(f"  Dist MAE mean : {da.mean():.2f} cm", flush=True)
    print(f"{'='*55}", flush=True)

# ── PASS 1: v6 ─────────────────────────────────────────────────────────────────
print("\nLoading v6 model...", flush=True)
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True, use_gradient_checkpointing=False,
)
model = PeftModel.from_pretrained(model, str(V6_ADAPTER))
FastVisionModel.for_inference(model)
model.eval()
print("  v6 loaded.\n", flush=True)

v6_l2, v6_dist, v6_parsed = [], [], 0
v6_per_sample = []
for i, s in enumerate(samples):
    l2, dm = eval_sample(model, tokenizer, s, "v6")
    if l2 is not None:
        v6_l2.append(l2); v6_dist.append(dm); v6_parsed += 1
        v6_per_sample.append({"id": s["id"], "obj1": s["obj1"], "obj2": s["obj2"],
                               "vec_l2_cm": round(l2*100,3), "dist_mae_cm": round(dm*100,3)})
    if (i+1) % LOG_EVERY == 0:
        cur = np.array(v6_l2)*100
        print(f"  v6 [{i+1}/{len(samples)}] parsed={v6_parsed}  "
              f"vec_l2={cur.mean():.2f}cm", flush=True)

print_stats("v6", v6_l2, v6_dist, v6_parsed, len(samples))

del model
gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()
print("\nv6 unloaded.", flush=True)

# ── PASS 2: base ───────────────────────────────────────────────────────────────
print("\nLoading base model...", flush=True)
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True, use_gradient_checkpointing=False,
)
FastVisionModel.for_inference(model)
model.eval()
print("  base loaded.\n", flush=True)

base_l2, base_dist, base_parsed = [], [], 0
base_per_sample = []
for i, s in enumerate(samples):
    l2, dm = eval_sample(model, tokenizer, s, "base")
    if l2 is not None:
        base_l2.append(l2); base_dist.append(dm); base_parsed += 1
        base_per_sample.append({"id": s["id"], "obj1": s["obj1"], "obj2": s["obj2"],
                                 "vec_l2_cm": round(l2*100,3), "dist_mae_cm": round(dm*100,3)})
    if (i+1) % LOG_EVERY == 0:
        cur = np.array(base_l2)*100
        print(f"  base [{i+1}/{len(samples)}] parsed={base_parsed}  "
              f"vec_l2={cur.mean():.2f}cm", flush=True)

print_stats("base", base_l2, base_dist, base_parsed, len(samples))

# ── save results ───────────────────────────────────────────────────────────────
summary = {
    "dataset": "NOCS (nocs_combined.jsonl)",
    "n_samples": len(samples),
    "seed": SEED,
    "v6": {
        "parsed": v6_parsed,
        "vec_l2_mean_cm":   round(float(np.mean(v6_l2))*100, 3),
        "vec_l2_median_cm": round(float(np.median(v6_l2))*100, 3),
        "vec_l2_p90_cm":    round(float(np.percentile(v6_l2, 90))*100, 3),
        "dist_mae_mean_cm": round(float(np.mean(v6_dist))*100, 3),
    },
    "base": {
        "parsed": base_parsed,
        "vec_l2_mean_cm":   round(float(np.mean(base_l2))*100, 3),
        "vec_l2_median_cm": round(float(np.median(base_l2))*100, 3),
        "vec_l2_p90_cm":    round(float(np.percentile(base_l2, 90))*100, 3),
        "dist_mae_mean_cm": round(float(np.mean(base_dist))*100, 3),
    },
}

json.dump(summary, open(OUT_DIR / "summary.json", "w"), indent=2)
with open(OUT_DIR / "v6_per_sample.jsonl", "w") as f:
    for r in v6_per_sample: f.write(json.dumps(r) + "\n")
with open(OUT_DIR / "base_per_sample.jsonl", "w") as f:
    for r in base_per_sample: f.write(json.dumps(r) + "\n")

print(f"\nResults saved to {OUT_DIR}/", flush=True)
print(f"\nFinal comparison:", flush=True)
print(f"  v6   vec_l2 mean = {summary['v6']['vec_l2_mean_cm']:.2f} cm  "
      f"median = {summary['v6']['vec_l2_median_cm']:.2f} cm  "
      f"p90 = {summary['v6']['vec_l2_p90_cm']:.2f} cm", flush=True)
print(f"  base vec_l2 mean = {summary['base']['vec_l2_mean_cm']:.2f} cm  "
      f"median = {summary['base']['vec_l2_median_cm']:.2f} cm  "
      f"p90 = {summary['base']['vec_l2_p90_cm']:.2f} cm", flush=True)
