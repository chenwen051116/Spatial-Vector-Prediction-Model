#!/usr/bin/env python3
"""Quick 10-per-dataset OOD test: runs both v6 and base model across multiple datasets."""
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import json, math, random, sys
from itertools import combinations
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
OUT_DIR    = PROJECT / "eval_quick_ood_results"
N_PER_DS   = 10
SEED       = 42
MAX_NEW_TOKENS = 512

OUT_DIR.mkdir(parents=True, exist_ok=True)
random.seed(SEED)

sys.path.insert(0, str(PROJECT))
from correction_mlp.collect_data import extract_json_block, get_10_values_from_json

OBJ_NAMES_LMO = {
    1:"ape", 2:"benchvise", 4:"camera", 5:"can", 6:"cat",
    8:"driller", 9:"duck", 10:"eggbox", 11:"glue", 12:"holepuncher",
    13:"iron", 14:"lamp", 15:"phone",
}

# ── metric helpers ─────────────────────────────────────────────────────────────
def vec_l2(pred, gt):
    return math.sqrt(sum((pred[i]-gt[i])**2 for i in [6,7,8]))

def dist_mae(pred, gt):
    return abs(pred[9]-gt[9])

def mean_cm(vals):
    v = [x for x in vals if x is not None]
    return round(float(np.mean(v))*100, 2) if v else None

# ── sample builders ────────────────────────────────────────────────────────────

def samples_from_jsonl(jsonl_path, n, seed=SEED):
    """Sample n rows from a standard JSONL dataset."""
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rng = random.Random(seed)
    selected = rng.sample(rows, min(n, len(rows)))
    out = []
    for d in selected:
        # resolve image path
        img_path = None
        for cand in [PROJECT / d.get("image_rel_path",""),
                     Path(d.get("source_image_path","")),
                     EXPANSION / d.get("image_rel_path","")]:
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue
        K = d.get("camera_K", [600,0,320,0,600,240,0,0,1])
        gt = (list(d["target_object_1_translation_m"]) +
              list(d["target_object_2_translation_m"]) +
              list(d["target_vector_object_1_to_2_m"]) +
              [float(d["target_distance_m"])])
        out.append({
            "img_path": img_path,
            "obj1": d["object_1_name"],
            "obj2": d["object_2_name"],
            "fx": K[0], "fy": K[4], "cx": K[2], "cy": K[5],
            "gt": gt,
        })
    return out


def samples_from_lmo(root, n, seed=SEED):
    """Build pairs from LMO BOP test directory."""
    root = Path(root)
    scene_gt  = json.load(open(root / "scene_gt.json"))
    scene_cam = json.load(open(root / "scene_camera.json"))
    all_pairs = []
    for img_id_str, anns in scene_gt.items():
        cam_K = scene_cam[img_id_str]["cam_K"]
        fx, fy, cx, cy = cam_K[0], cam_K[4], cam_K[2], cam_K[5]
        count = {}
        for a in anns: count[a["obj_id"]] = count.get(a["obj_id"],0)+1
        valid = [(a["obj_id"], a["cam_t_m2c"]) for a in anns
                 if count[a["obj_id"]]==1 and a["cam_t_m2c"][2]>0
                 and a["obj_id"] in OBJ_NAMES_LMO]
        img_path = root / "rgb" / f"{int(img_id_str):06d}.png"
        if not img_path.exists(): continue
        for (o1,t1),(o2,t2) in combinations(valid,2):
            p1=[x/1000 for x in t1]; p2=[x/1000 for x in t2]
            v=[p2[i]-p1[i] for i in range(3)]
            all_pairs.append({
                "img_path": img_path, "obj1": OBJ_NAMES_LMO[o1], "obj2": OBJ_NAMES_LMO[o2],
                "fx":fx,"fy":fy,"cx":cx,"cy":cy,
                "gt": p1+p2+v+[math.sqrt(sum(x**2 for x in v))],
            })
    rng = random.Random(seed)
    return rng.sample(all_pairs, min(n, len(all_pairs)))


# ── dataset registry ────────────────────────────────────────────────────────────
DATASETS = {
    "In-dist val (YCBV+HC6D)": lambda: samples_from_jsonl(
        PROJECT / "real_dataset_v6_val.jsonl", N_PER_DS),
    "NOCS (real OOD)": lambda: samples_from_jsonl(
        EXPANSION / "data_nocs_combined/nocs_combined.jsonl", N_PER_DS),
    "LMO (real OOD)": lambda: samples_from_lmo(
        EXPANSION / "lmo_bop/extracted/test/000002", N_PER_DS),
    "HOPE (synthetic)": lambda: samples_from_jsonl(
        EXPANSION / "converted_datasets/hope/hope_full.jsonl", N_PER_DS),
    "HOT3D (synthetic)": lambda: samples_from_jsonl(
        EXPANSION / "converted_datasets/hot3d/hot3d_full.jsonl", N_PER_DS),
    "HANDAL (synthetic)": lambda: samples_from_jsonl(
        EXPANSION / "converted_datasets/handal/handal_full.jsonl", N_PER_DS),
}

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
        f"Estimate 3D positions of \"{s['obj1']}\" and \"{s['obj2']}\" "
        f"in the image in camera space (meters). "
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
    else:  # base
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

# ── pre-load all samples (before loading any model) ───────────────────────────
all_samples = {}
for ds_name, loader in DATASETS.items():
    samples = loader()
    if samples:
        all_samples[ds_name] = samples
        print(f"  Loaded {len(samples)} samples from {ds_name}", flush=True)
    else:
        print(f"  Skipping {ds_name} (no samples found)", flush=True)

results = {ds: {"n": len(s), "v6_l2": [], "base_l2": [],
                "v6_parsed": 0, "base_parsed": 0}
           for ds, s in all_samples.items()}

# ── PASS 1: v6 ────────────────────────────────────────────────────────────────
print("\nLoading v6 model...", flush=True)
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True, use_gradient_checkpointing=False,
)
model = PeftModel.from_pretrained(model, str(V6_ADAPTER))
FastVisionModel.for_inference(model)
model.eval()
print("  v6 loaded.", flush=True)

for ds_name, samples in all_samples.items():
    print(f"\n── v6 on {ds_name} ──", flush=True)
    for j, s in enumerate(samples):
        err, _ = eval_sample(model, tokenizer, s, "v6")
        if err is not None:
            results[ds_name]["v6_l2"].append(err)
            results[ds_name]["v6_parsed"] += 1
            print(f"  [{j+1}] {err*100:.1f}cm", flush=True)
        else:
            print(f"  [{j+1}] FAIL", flush=True)

# free GPU memory
del model
gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()
print("\nv6 unloaded.", flush=True)

# ── PASS 2: base ──────────────────────────────────────────────────────────────
print("\nLoading base model...", flush=True)
model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True, use_gradient_checkpointing=False,
)
FastVisionModel.for_inference(model)
model.eval()
print("  base loaded.", flush=True)

for ds_name, samples in all_samples.items():
    print(f"\n── base on {ds_name} ──", flush=True)
    for j, s in enumerate(samples):
        err, _ = eval_sample(model, tokenizer, s, "base")
        if err is not None:
            results[ds_name]["base_l2"].append(err)
            results[ds_name]["base_parsed"] += 1
            print(f"  [{j+1}] {err*100:.1f}cm", flush=True)
        else:
            print(f"  [{j+1}] FAIL", flush=True)

# ── summary table ──────────────────────────────────────────────────────────────
summary = {}
print("\n" + "="*72, flush=True)
print(f"{'Dataset':<32} {'v6':>10} {'base':>10} {'v6 parsed':>10}", flush=True)
print("-"*72, flush=True)
for ds, r in results.items():
    v6_cm   = mean_cm(r["v6_l2"])
    base_cm = mean_cm(r["base_l2"])
    v6s   = f"{v6_cm} cm"   if v6_cm   is not None else "N/A"
    bases = f"{base_cm} cm" if base_cm is not None else "N/A"
    print(f"{ds:<32} {v6s:>10} {bases:>10}  {r['v6_parsed']}/{r['n']}", flush=True)
    summary[ds] = {"n": r["n"], "v6_mean_cm": v6_cm, "base_mean_cm": base_cm,
                   "v6_parsed": r["v6_parsed"], "base_parsed": r["base_parsed"]}
print("="*72, flush=True)

json.dump(summary, open(OUT_DIR / "summary.json", "w"), indent=2)
print(f"\nSaved to {OUT_DIR}/summary.json", flush=True)
