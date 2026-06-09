#!/usr/bin/env python3
"""Evaluate v6 on LMO test (real images, OOD for v6 trained on YCBV+HouseCAT6D)."""
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import json, math, random, sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

PROJECT    = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
LMO_ROOT   = Path(os.environ.get("SVP_DATA", str(Path(__file__).resolve().parent.parent / "datasets"))) / "lmo_bop/extracted/test/000002"
V6_ADAPTER = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"
OUT_DIR    = PROJECT / "eval_v6_lmo_ood_results"
MAX_SAMPLES    = 500
SEED           = 42
MAX_NEW_TOKENS = 512

OBJ_NAMES = {
    1: "ape", 2: "benchvise", 4: "camera", 5: "can", 6: "cat",
    8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher",
    13: "iron", 14: "lamp", 15: "phone",
}

OUT_DIR.mkdir(parents=True, exist_ok=True)
random.seed(SEED)

sys.path.insert(0, str(PROJECT))
from correction_mlp.collect_data import extract_json_block, get_10_values_from_json

# ── metric helpers ─────────────────────────────────────────────────────────────
def vec_l2(pred, gt):
    return math.sqrt(sum((pred[i] - gt[i])**2 for i in [6, 7, 8]))

def dist_mae(pred, gt):
    return abs(pred[9] - gt[9])

# ── build sample list ──────────────────────────────────────────────────────────
print("Building LMO pair list...", flush=True)
scene_gt  = json.load(open(LMO_ROOT / "scene_gt.json"))
scene_cam = json.load(open(LMO_ROOT / "scene_camera.json"))

samples = []
for img_id_str, anns in scene_gt.items():
    cam_K = scene_cam[img_id_str]["cam_K"]
    fx, fy, cx, cy = cam_K[0], cam_K[4], cam_K[2], cam_K[5]

    obj_count = {}
    for ann in anns:
        obj_count[ann["obj_id"]] = obj_count.get(ann["obj_id"], 0) + 1

    valid = [
        (ann["obj_id"], ann["cam_t_m2c"])
        for ann in anns
        if obj_count[ann["obj_id"]] == 1
        and ann["cam_t_m2c"][2] > 0
        and ann["obj_id"] in OBJ_NAMES
    ]

    img_path = LMO_ROOT / "rgb" / f"{int(img_id_str):06d}.png"
    if not img_path.exists():
        continue

    for (oid1, t1_mm), (oid2, t2_mm) in combinations(valid, 2):
        t1  = [x / 1000.0 for x in t1_mm]
        t2  = [x / 1000.0 for x in t2_mm]
        vec = [t2[i] - t1[i] for i in range(3)]
        dist = math.sqrt(sum(v**2 for v in vec))
        samples.append({
            "img_path": str(img_path),
            "obj1_name": OBJ_NAMES[oid1],
            "obj2_name": OBJ_NAMES[oid2],
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "gt": t1 + t2 + vec + [dist],
        })

print(f"  Total pairs available: {len(samples)}", flush=True)
selected = random.sample(samples, min(MAX_SAMPLES, len(samples)))
print(f"  Evaluating: {len(selected)} pairs", flush=True)

# ── load model ─────────────────────────────────────────────────────────────────
print("\nLoading v6 model...", flush=True)
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
    use_gradient_checkpointing=False,
)
model = PeftModel.from_pretrained(model, str(V6_ADAPTER))
FastVisionModel.for_inference(model)
model.eval()
print("  Model loaded.", flush=True)

# ── evaluate ───────────────────────────────────────────────────────────────────
l2_list, dist_list = [], []
parse_ok = 0
records  = []

for i, s in enumerate(selected):
    image = Image.open(s["img_path"]).convert("RGB")

    question = (
        f"Camera intrinsics: fx={s['fx']:.2f}, fy={s['fy']:.2f}, "
        f"cx={s['cx']:.2f}, cy={s['cy']:.2f}. "
        f"Think step by step: identify both objects in the image, estimate their "
        f"3D positions in camera space using visual depth cues and the camera "
        f"intrinsics, then compute the spatial vector from \"{s['obj1_name']}\" "
        f"to \"{s['obj2_name']}\". Return your reasoning followed by a JSON object "
        f"with keys: object_1_name, object_2_name, object_1_translation_m, "
        f"object_2_translation_m, vector_object_1_to_2_m, distance_m."
    )

    messages = [{"role": "user", "content": [
        {"type": "text",  "text": question},
        {"type": "image", "image": image},
    ]}]
    text_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text=[text_prompt], images=[image],
                       return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        gen_ids = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
        )
    response = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

    pred_json, _, _ = extract_json_block(response)
    rec = {"img_path": s["img_path"], "obj1": s["obj1_name"], "obj2": s["obj2_name"],
           "parsed": False, "vec_l2_cm": None, "dist_mae_cm": None}

    if pred_json is not None:
        pred_vals = get_10_values_from_json(pred_json)
        if pred_vals is not None:
            l2 = vec_l2(pred_vals, s["gt"])
            dm = dist_mae(pred_vals, s["gt"])
            l2_list.append(l2)
            dist_list.append(dm)
            parse_ok += 1
            rec.update({"parsed": True, "vec_l2_cm": round(l2 * 100, 3),
                         "dist_mae_cm": round(dm * 100, 3)})

    records.append(rec)

    if (i + 1) % 50 == 0:
        msg = (f"  [{i+1}/{len(selected)}] parsed={parse_ok} "
               f"vec_l2={np.mean(l2_list)*100:.2f}cm") if l2_list else \
              f"  [{i+1}/{len(selected)}] parsed=0"
        print(msg, flush=True)

# ── results ────────────────────────────────────────────────────────────────────
metrics = {
    "dataset": "lmo_test_real_ood",
    "n_total": len(selected),
    "n_parsed": parse_ok,
    "parse_rate": round(parse_ok / len(selected), 4),
    "vec_l2_mean_cm":   round(float(np.mean(l2_list))            * 100, 3),
    "vec_l2_median_cm": round(float(np.median(l2_list))          * 100, 3),
    "vec_l2_p90_cm":    round(float(np.percentile(l2_list, 90)) * 100, 3),
    "dist_mae_mean_cm": round(float(np.mean(dist_list))          * 100, 3),
}

print("\n" + "=" * 60, flush=True)
print("  LMO OOD EVALUATION — v6 raw", flush=True)
print("=" * 60, flush=True)
print(f"  Parsed:        {parse_ok}/{len(selected)} ({metrics['parse_rate']*100:.1f}%)", flush=True)
print(f"  Vec L2 mean:   {metrics['vec_l2_mean_cm']} cm", flush=True)
print(f"  Vec L2 median: {metrics['vec_l2_median_cm']} cm", flush=True)
print(f"  Vec L2 p90:    {metrics['vec_l2_p90_cm']} cm", flush=True)
print(f"  Dist MAE mean: {metrics['dist_mae_mean_cm']} cm", flush=True)
print("=" * 60, flush=True)

json.dump(metrics,  open(OUT_DIR / "metrics.json",      "w"), indent=2)
json.dump(records,  open(OUT_DIR / "predictions.json",  "w"), indent=2)
print(f"\n  Saved to {OUT_DIR}", flush=True)
