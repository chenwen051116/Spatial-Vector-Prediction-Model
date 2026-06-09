#!/usr/bin/env python3
"""
In-Set Data Portal — browse real_dataset_v6_val, run v6 / MLP / base,
compare against JSONL ground-truth annotations.

Usage:
    venv_qwen3/bin/python3 demo_inset_portal.py [--port 5008]
"""

import os, sys, json, math, base64, re, traceback
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from pathlib import Path
from io import BytesIO

import numpy as np
import cv2
import torch
from PIL import Image
from flask import Flask, request, jsonify

PROJECT    = Path(__file__).parent
EXPANSION  = Path(os.environ.get("SVP_DATA", str(Path(__file__).resolve().parent.parent / "datasets")))
V6_ADAPTER = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"
MLP_CKPT   = PROJECT / "correction_mlp/checkpoints_v6/best.pt"
MLP_NORM   = PROJECT / "correction_mlp/data/norm_stats.json"
VAL_JSONL  = PROJECT / "real_dataset_v6_val.jsonl"

app = Flask(__name__)

# ── load sample index ─────────────────────────────────────────────────────────
print("Loading val index…")
VAL_ROWS = []
with open(VAL_JSONL) as f:
    for line in f:
        line = line.strip()
        if line:
            VAL_ROWS.append(json.loads(line))
print(f"  {len(VAL_ROWS)} samples indexed.")

def resolve_image(row):
    for cand in [Path(row.get("source_image_path", "")),
                 PROJECT / row.get("image_rel_path", ""),
                 EXPANSION / row.get("image_rel_path", "")]:
        if cand and Path(cand).exists():
            return Path(cand)
    return None

# ── model loading ─────────────────────────────────────────────────────────────
print("Loading v6 model…")
from unsloth import FastVisionModel
from peft import PeftModel

model, tokenizer = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
)
model = PeftModel.from_pretrained(model, str(V6_ADAPTER))
FastVisionModel.for_inference(model)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"v6 model ready on {device}")

# ── correction MLP ────────────────────────────────────────────────────────────
mlp_model = None
mlp_norm  = None
mlp_available = False

sys.path.insert(0, str(PROJECT / "correction_mlp"))
from collect_data import (find_number_char_spans, char_spans_to_token_indices,
                           get_10_values_from_json, extract_json_block)

if MLP_CKPT.exists():
    try:
        from model import CorrectionMLPWithConfidence
        from value_mlp import ValueCorrectionMLP
        state = torch.load(MLP_CKPT, map_location="cpu")
        sd    = state.get("model_state", state)
        if any("confidence" in k for k in sd.keys()):
            pos_dim    = sd["pos_embed.weight"].shape[1]
            hidden_dim = sd["proj.weight"].shape[1] - pos_dim
            mlp_model  = CorrectionMLPWithConfidence(hidden_dim=hidden_dim)
        else:
            mlp_model = ValueCorrectionMLP()
        mlp_model.load_state_dict(sd, strict=False)
        mlp_model.eval()
        if MLP_NORM.exists():
            mlp_norm = json.loads(MLP_NORM.read_text())
        mlp_available = True
        print("Correction MLP loaded.")
    except Exception as e:
        print(f"MLP load skipped: {e}")

# ── helpers ───────────────────────────────────────────────────────────────────
def l2(a, b):
    return math.sqrt(sum((a[i]-b[i])**2 for i in range(3)))

def parse3(v):
    try:
        return [float(v[0]), float(v[1]), float(v[2])]
    except Exception:
        return None

def extract_json(text):
    d, _, _ = extract_json_block(text)
    if d is None:
        return None, "No JSON found"
    return d, None

def apply_mlp(hidden_tensor, conf_scale=0.05):
    if mlp_model is None or hidden_tensor is None:
        return None, None
    with torch.no_grad():
        out = mlp_model(hidden_tensor)
    if isinstance(out, tuple):
        corrected_norm = out[0].squeeze(0)
        log_error      = out[1].squeeze()
        expected_err   = torch.exp(log_error).item()
        conf = float(torch.exp(-torch.tensor(expected_err) / conf_scale))
    else:
        corrected_norm = out.squeeze(0)
        conf = None
    corrected = corrected_norm.tolist()
    if mlp_norm:
        mu = mlp_norm["mean"]; sd_ = mlp_norm["std"]
        corrected = [corrected[i] * sd_[i] + mu[i] for i in range(10)]
    return corrected, conf

def vals_to_result(vals, conf=None):
    p1 = vals[0:3]; p2 = vals[3:6]; vec = vals[6:9]; dist = vals[9]
    r = {
        "obj1_m":      [round(x, 4) for x in p1],
        "obj2_m":      [round(x, 4) for x in p2],
        "vector_m":    [round(x, 4) for x in vec],
        "distance_m":  round(dist, 4),
        "distance_cm": round(dist * 100, 2),
    }
    if conf is not None:
        r["confidence"] = round(conf * 100, 1)
    return r

def proj_pt(K, pt_m):
    x, y, z = pt_m
    if z <= 0: return None
    px = int(K[0, 0] * x / z + K[0, 2])
    py = int(K[1, 1] * y / z + K[1, 2])
    return (px, py)

def draw_label(arr, text, pt, color, H, W):
    x, y = pt
    x = max(2, min(W - len(text)*9 - 12, x))
    y = max(20, min(H - 6, y))
    tw = len(text) * 9 + 8
    cv2.rectangle(arr, (x, y - 18), (x + tw, y + 4), (0, 0, 0), -1)
    cv2.putText(arr, text, (x + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

def annotate_image(pil_img, K, gt_result, model_variants):
    """Draw GT (green) and model predictions on a copy of the image."""
    arr = np.array(pil_img.convert("RGB"))
    H, W = arr.shape[:2]

    STYLES = {
        "gt":        {"color": (50, 220, 80),   "label": "GT"},
        "raw":       {"color": (100, 180, 255),  "label": "v6"},
        "corrected": {"color": (200, 80, 255),   "label": "MLP"},
        "base":      {"color": (80, 220, 160),   "label": "base"},
    }

    all_entries = []
    if gt_result:
        all_entries.append(("gt", gt_result))
    for key in ["base", "raw", "corrected"]:
        if model_variants.get(key):
            all_entries.append((key, model_variants[key]))

    for key, d in all_entries:
        style = STYLES[key]
        color = style["color"]
        lbl   = style["label"]

        p1 = proj_pt(K, d["obj1_m"])
        p2 = proj_pt(K, d["obj2_m"])

        if p1 and 0 <= p1[0] < W and 0 <= p1[1] < H:
            cv2.circle(arr, p1, 10, color, -1)
            cv2.circle(arr, p1, 10, (255,255,255), 2)
            draw_label(arr, f"{lbl} obj1", p1, color, H, W)

        if p2 and 0 <= p2[0] < W and 0 <= p2[1] < H:
            cv2.circle(arr, p2, 10, color, -1)
            cv2.circle(arr, p2, 10, (255,255,255), 2)
            draw_label(arr, f"{lbl} obj2", p2, color, H, W)

        if p1 and p2:
            dx = p2[0]-p1[0]; dy = p2[1]-p1[1]
            alen = math.sqrt(dx*dx+dy*dy)
            tip = max(0.04, min(0.3, 20.0/(alen+1e-6)))
            cv2.arrowedLine(arr, p1, p2, color, 3 if key=="gt" else 2,
                            tipLength=tip, line_type=cv2.LINE_AA)

    _, enc = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(enc.tobytes()).decode()

def vs_gt(variant, gt):
    if not variant or not gt:
        return None
    gv = gt["vector_m"];  pv = variant["vector_m"]
    vec_l2_cm = round(l2(pv, gv) * 100, 2)
    dist_err  = round(abs(variant["distance_cm"] - gt["distance_cm"]), 2)
    vec_x = round((pv[0]-gv[0])*100, 2)
    vec_y = round((pv[1]-gv[1])*100, 2)
    vec_z = round((pv[2]-gv[2])*100, 2)
    gv_a = np.array(gv, float); pv_a = np.array(pv, float)
    gn = np.linalg.norm(gv_a); pn = np.linalg.norm(pv_a)
    if gn > 1e-9 and pn > 1e-9:
        cos_a = float(np.dot(gv_a, pv_a)/(gn*pn))
        angle_deg = round(math.degrees(math.acos(max(-1.0, min(1.0, cos_a)))), 2)
    else:
        angle_deg = None
    return {"vec_cm": vec_l2_cm, "dist_cm": dist_err,
            "vec_x": vec_x, "vec_y": vec_y, "vec_z": vec_z,
            "angle_deg": angle_deg,
            "vector_l2_error_cm": vec_l2_cm, "distance_error_cm": dist_err}

# ── routes ────────────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    return jsonify({"mlp_available": mlp_available, "n_samples": len(VAL_ROWS)})

@app.route("/api/samples")
def api_samples():
    out = []
    for i, r in enumerate(VAL_ROWS):
        out.append({
            "idx": i,
            "dataset": r.get("dataset_name",""),
            "scene_id": r.get("scene_id", ""),
            "image_id": r.get("image_id", ""),
            "obj1": r.get("object_1_name",""),
            "obj2": r.get("object_2_name",""),
        })
    return jsonify(out)

@app.route("/api/sample/<int:idx>")
def api_sample(idx):
    if idx < 0 or idx >= len(VAL_ROWS):
        return jsonify({"error": "out of range"}), 404
    row = VAL_ROWS[idx]
    img_path = resolve_image(row)
    if img_path is None:
        return jsonify({"error": "image not found"}), 404

    pil_img = Image.open(img_path).convert("RGB")
    buf = BytesIO(); pil_img.save(buf, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    K_flat = row.get("camera_K", [600,0,320,0,600,240,0,0,1])
    gt_vals = (list(row["target_object_1_translation_m"]) +
               list(row["target_object_2_translation_m"]) +
               list(row["target_vector_object_1_to_2_m"]) +
               [float(row["target_distance_m"])])
    dist_gt = math.sqrt(sum(v**2 for v in row["target_vector_object_1_to_2_m"]))

    return jsonify({
        "idx": idx,
        "dataset": row.get("dataset_name",""),
        "scene_id": row.get("scene_id",""),
        "image_id": row.get("image_id",""),
        "obj1": row.get("object_1_name",""),
        "obj2": row.get("object_2_name",""),
        "question": row.get("question",""),
        "camera_K": K_flat,
        "gt": {
            "obj1_m":      [round(x,4) for x in row["target_object_1_translation_m"]],
            "obj2_m":      [round(x,4) for x in row["target_object_2_translation_m"]],
            "vector_m":    [round(x,4) for x in row["target_vector_object_1_to_2_m"]],
            "distance_m":  round(float(row["target_distance_m"]),4),
            "distance_cm": round(float(row["target_distance_m"])*100,2),
        },
        "img_b64": img_b64,
        "img_size": list(pil_img.size),
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data      = request.get_json()
        idx       = int(data["idx"])
        use_mlp   = data.get("use_mlp", True) and mlp_available
        run_base  = data.get("run_base", False)
        max_tok   = int(data.get("max_new_tokens", 512))
        conf_scl  = float(data.get("conf_scale", 0.05))

        if idx < 0 or idx >= len(VAL_ROWS):
            return jsonify({"error": "sample index out of range"}), 400

        row = VAL_ROWS[idx]
        img_path = resolve_image(row)
        if img_path is None:
            return jsonify({"error": "image file not found on disk"}), 400

        pil_img = Image.open(img_path).convert("RGB")
        W, H    = pil_img.size
        K_flat  = row.get("camera_K", [600,0,320,0,600,240,0,0,1])
        K = np.array([[K_flat[0], K_flat[1], K_flat[2]],
                      [K_flat[3], K_flat[4], K_flat[5]],
                      [K_flat[6], K_flat[7], K_flat[8]]], dtype=np.float64)

        obj1 = row["object_1_name"]
        obj2 = row["object_2_name"]
        question = row["question"]  # exact question used during training

        gt_result = {
            "obj1_m":      [round(x,4) for x in row["target_object_1_translation_m"]],
            "obj2_m":      [round(x,4) for x in row["target_object_2_translation_m"]],
            "vector_m":    [round(x,4) for x in row["target_vector_object_1_to_2_m"]],
            "distance_m":  round(float(row["target_distance_m"]),4),
            "distance_cm": round(float(row["target_distance_m"])*100,2),
        }

        # ── v6 inference ───────────────────────────────────────────────────────
        messages = [{"role": "user", "content": [
            {"type": "text",  "text": question},
            {"type": "image", "image": pil_img},
        ]}]
        text_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text=text_prompt, images=[pil_img],
                           return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        captured_hs = []
        def _hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if hs is not None:
                captured_hs.append(hs[:, -1, :].detach().cpu().float())
        handle = model.base_model.model.language_model.layers[-1].register_forward_hook(_hook)

        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=max_tok,
                                     do_sample=False, use_cache=True)
        handle.remove()

        raw_response = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
        pred_json, json_err = extract_json(raw_response)

        model_raw = None
        if pred_json:
            vals = get_10_values_from_json(pred_json)
            if vals:
                model_raw = vals_to_result(vals)

        # MLP correction — assemble per-value hidden states (same as apriltag portal)
        model_corrected = None
        if use_mlp and model_raw and captured_hs and pred_json:
            try:
                gen_hs_t  = torch.cat(captured_hs, dim=0)  # (n_gen_tokens, hidden_dim)
                pred_vals = get_10_values_from_json(pred_json)
                if pred_vals is not None:
                    resp_enc = tokenizer(text=raw_response, return_offsets_mapping=True,
                                         return_tensors="pt", add_special_tokens=False)
                    offsets    = resp_enc["offset_mapping"][0]
                    json_start = raw_response.find("{")
                    if json_start >= 0:
                        spans  = find_number_char_spans(raw_response, json_start, pred_vals)
                        if spans is not None:
                            groups = char_spans_to_token_indices(spans, offsets, 0)
                            if len(groups) == 10 and all(len(g) > 0 for g in groups):
                                vecs = []
                                for g in groups:
                                    toks = torch.tensor(g, dtype=torch.long)
                                    toks = toks[toks < gen_hs_t.shape[0]]
                                    if len(toks) > 0:
                                        vecs.append(gen_hs_t[toks].mean(0))
                                if len(vecs) == 10:
                                    hidden_tensor = torch.stack(vecs, 0).unsqueeze(0)
                                    corrected_vals, conf = apply_mlp(hidden_tensor, conf_scl)
                                    if corrected_vals:
                                        model_corrected = vals_to_result(corrected_vals, conf)
            except Exception as ex:
                print(f"MLP error: {ex}")

        # ── base model ─────────────────────────────────────────────────────────
        base_result = None
        base_response = None
        if run_base:
            FEW_Q = (
                f"Camera intrinsics: fx={K_flat[0]:.2f}, fy={K_flat[4]:.2f}, "
                f"cx={K_flat[2]:.2f}, cy={K_flat[5]:.2f}. "
                f"Output ONLY a JSON object with no explanation. "
                f"Estimate 3D positions of \"{obj1}\" and \"{obj2}\" in camera space (meters). "
                f"Required keys: object_1_name, object_2_name, "
                f"object_1_translation_m (list [x,y,z]), object_2_translation_m (list [x,y,z]), "
                f"vector_object_1_to_2_m (list [x,y,z]), distance_m (float)."
            )
            FEW_SHOT_Q = (
                "Camera intrinsics: fx=600.00, fy=600.00, cx=320.00, cy=240.00. "
                "Output ONLY a JSON object with no explanation. "
                "Estimate 3D positions of \"mug\" and \"bottle\" in camera space (meters). "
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
            base_msgs = [
                {"role": "user",      "content": [{"type": "text", "text": FEW_SHOT_Q}]},
                {"role": "assistant", "content": [{"type": "text", "text": FEW_SHOT_A}]},
                {"role": "user",      "content": [
                    {"type": "text",  "text": FEW_Q},
                    {"type": "image", "image": pil_img},
                ]},
            ]
            base_text = tokenizer.apply_chat_template(
                base_msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
            base_inputs = tokenizer(text=base_text, images=[pil_img],
                                     return_tensors="pt").to(device)
            base_plen = base_inputs["input_ids"].shape[1]
            with model.disable_adapter():
                with torch.no_grad():
                    base_gen = model.generate(**base_inputs, max_new_tokens=max_tok,
                                              do_sample=False, use_cache=True)
            base_response = tokenizer.decode(base_gen[0][base_plen:], skip_special_tokens=True)
            base_json, _ = extract_json(base_response)
            if base_json:
                bv = get_10_values_from_json(base_json)
                if bv:
                    base_result = vals_to_result(bv)

        # ── annotated image ────────────────────────────────────────────────────
        model_variants = {}
        if model_raw:       model_variants["raw"]       = model_raw
        if model_corrected: model_variants["corrected"] = model_corrected
        if base_result:     model_variants["base"]      = base_result
        annotated_b64 = annotate_image(pil_img, K, gt_result, model_variants)

        best = model_corrected or model_raw

        all_variants = {
            "base":      {"data": base_result,      "label": "Base (no FT)",
                          "err": vs_gt(base_result,      gt_result)},
            "raw":       {"data": model_raw,        "label": "v6 raw",
                          "err": vs_gt(model_raw,        gt_result)},
            "corrected": {"data": model_corrected,  "label": "v6 + MLP",
                          "err": vs_gt(model_corrected,  gt_result)},
        }

        return jsonify({
            "success":          True,
            "idx":              idx,
            "object_1":         obj1,
            "object_2":         obj2,
            "dataset":          row.get("dataset_name",""),
            "params":           {"use_mlp": use_mlp, "run_base": run_base,
                                 "max_new_tokens": max_tok},
            "gt":               gt_result,
            "model_raw":        model_raw,
            "model_corrected":  model_corrected,
            "base_model":       base_result,
            "all_variants":     all_variants,
            "comparison":       vs_gt(best, gt_result),
            "annotated_b64":    annotated_b64,
            "raw_response":     raw_response[-1000:],
            "base_response":    base_response[-400:] if base_response else None,
            "camera_K":         K_flat,
            "img_size":         [W, H],
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ── embedded HTML ─────────────────────────────────────────────────────────────
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>In-Set Data Portal — Spatial Vector Prediction</title>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg:      #0d0d1a;
  --card:    #161626;
  --border:  #252540;
  --border2: #2e2e50;
  --muted:   #475569;
  --sub:     #64748b;
  --text:    #e2e8f0;
  --purple:  #818cf8;
  --blue:    #60a5fa;
  --green:   #4ade80;
  --yellow:  #fbbf24;
  --red:     #f87171;
  --accent:  #4f46e5;
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg); color: var(--text);
  min-height: 100vh; padding: 24px 14px 60px;
  display: flex; flex-direction: column; align-items: center;
}
h1 {
  font-size: 1.75rem; font-weight: 700;
  background: linear-gradient(135deg, #60a5fa, #a78bfa);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  margin-bottom: 4px; text-align: center;
}
.subtitle { color: var(--sub); font-size: .82rem; margin-bottom: 20px; text-align: center; }
.wrap { width: 100%; max-width: 1100px; }

.card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 14px; padding: 18px 20px; margin-bottom: 14px;
}
.card-title {
  font-size: .72rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; color: var(--purple); margin-bottom: 12px;
}

/* ── two-pane layout ── */
.main-grid { display: grid; grid-template-columns: 360px 1fr; gap: 14px; }
@media(max-width:780px){ .main-grid{ grid-template-columns:1fr; } }

/* ── search / filter ── */
.search-bar {
  display: flex; gap: 8px; margin-bottom: 10px;
}
.search-bar input {
  flex: 1; background: #1e1e35; border: 1px solid var(--border2);
  border-radius: 8px; color: var(--text); padding: 7px 10px;
  font-size: .88rem; outline: none;
}
.search-bar input:focus { border-color: var(--purple); }
.search-bar select {
  background: #1e1e35; border: 1px solid var(--border2);
  border-radius: 8px; color: var(--text); padding: 7px 8px;
  font-size: .82rem; outline: none; cursor: pointer;
}

/* ── sample list ── */
#sample-list {
  height: 460px; overflow-y: auto; border: 1px solid var(--border);
  border-radius: 8px; background: #111120;
}
.sample-item {
  padding: 9px 12px; cursor: pointer; border-bottom: 1px solid var(--border);
  transition: background .15s;
}
.sample-item:last-child { border-bottom: none; }
.sample-item:hover { background: #1a1a30; }
.sample-item.active { background: #1e1e40; border-left: 3px solid var(--purple); }
.si-obj { font-size: .9rem; font-weight: 600; }
.si-meta { font-size: .73rem; color: var(--sub); margin-top: 2px; }

/* ── pagination ── */
.pager { display: flex; align-items: center; gap: 6px; margin-top: 8px; }
.pager button {
  background: #1e1e35; border: 1px solid var(--border2); border-radius: 6px;
  color: var(--text); padding: 4px 10px; font-size: .8rem; cursor: pointer;
}
.pager button:disabled { opacity: .4; cursor: default; }
.pager span { font-size: .8rem; color: var(--sub); }

/* ── random button ── */
.rnd-btn {
  display: block; width: 100%; margin-top: 8px; padding: 8px;
  background: #1e1e35; border: 1px solid var(--border2);
  border-radius: 8px; color: var(--sub); font-size: .83rem;
  cursor: pointer; text-align: center; transition: background .15s;
}
.rnd-btn:hover { background: #252545; color: var(--text); }

/* ── preview pane ── */
#preview-img { max-width: 100%; border-radius: 8px; display: block; margin-bottom: 10px; }
.gt-box { background: #051a0e; border: 1px solid #16a34a; border-radius: 8px; padding: 12px; margin-bottom: 10px; }
.gt-box .box-title { font-size: .7rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: var(--green); margin-bottom: 8px; }

/* ── model options ── */
.opt-row { display:flex; align-items:center; justify-content:space-between; padding:8px 0; border-bottom:1px solid var(--border); }
.opt-row:last-child { border-bottom:none; }
.opt-info .t-label { font-size:.9rem; font-weight:600; }
.opt-info .t-desc  { font-size:.75rem; color:var(--sub); margin-top:2px; }
.toggle-switch { position:relative; width:44px; height:24px; flex-shrink:0; }
.toggle-switch input { opacity:0; width:0; height:0; }
.toggle-switch .slider { position:absolute; cursor:pointer; inset:0; background:#2e2e50; border-radius:24px; transition:.25s; }
.toggle-switch .slider:before { content:''; position:absolute; width:18px; height:18px; background:#fff; border-radius:50%; left:3px; top:3px; transition:.25s; }
.toggle-switch input:checked + .slider { background:var(--accent); }
.toggle-switch input:checked + .slider:before { transform:translateX(20px); }
.toggle-switch input:disabled + .slider { opacity:.4; cursor:not-allowed; }

/* ── run button ── */
#run-btn {
  display:block; width:100%; margin-top:14px; padding:12px;
  background:linear-gradient(135deg,#4f46e5,#7c3aed);
  color:#fff; font-size:1rem; font-weight:600;
  border:none; border-radius:10px; cursor:pointer; transition:opacity .2s;
}
#run-btn:disabled { opacity:.4; cursor:not-allowed; }

/* ── spinner ── */
#spinner { display:none; text-align:center; padding:20px; color:#94a3b8; }
.dot-pulse span { display:inline-block; width:8px; height:8px; background:var(--purple); border-radius:50%; margin:0 3px; animation:dp .9s ease-in-out infinite; }
.dot-pulse span:nth-child(2){animation-delay:.15s} .dot-pulse span:nth-child(3){animation-delay:.30s}
@keyframes dp{0%,80%,100%{transform:scale(.7);opacity:.5}40%{transform:scale(1.1);opacity:1}}

/* ── comparison banner ── */
.cmp-banner { border-radius:10px; padding:14px 16px; margin-bottom:12px; font-size:.88rem; }
.cmp-banner.good  { background:#052e16; border:1px solid #16a34a; }
.cmp-banner.ok    { background:#1c1207; border:1px solid #ca8a04; }
.cmp-banner.poor  { background:#1c0505; border:1px solid #dc2626; }
.cmp-headline { font-size:1.1rem; font-weight:700; margin-bottom:10px; }
.cmp-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(140px,1fr)); gap:8px; }
.cmp-cell { background:rgba(255,255,255,.05); border-radius:8px; padding:8px 10px; }
.cmp-cell .metric { font-size:.68rem; color:#94a3b8; text-transform:uppercase; letter-spacing:.06em; }
.cmp-cell .val { font-size:1.2rem; font-weight:700; margin-top:2px; }
.val.green{color:var(--green)} .val.yellow{color:var(--yellow)} .val.red{color:var(--red)}

/* ── kv pairs ── */
.kv { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; font-size:.85rem; flex-wrap:wrap; gap:3px; }
.kv .k { color:#94a3b8; white-space:nowrap; }
.kv .v { font-family:monospace; font-size:.8rem; text-align:right; }
.kv .dist-v { font-size:1rem; font-weight:700; color:var(--yellow); }
.divider { border-top:1px solid var(--border); margin:8px 0; }

/* ── side-by-side result boxes ── */
.side-by-side { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media(max-width:580px){.side-by-side{grid-template-columns:1fr}}
.result-box { background:#1a1a2e; border:1px solid var(--border); border-radius:10px; padding:14px; }
.box-title { font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; margin-bottom:10px; }

/* ── variants table ── */
#variants-card table { width:100%; border-collapse:collapse; font-size:.84rem; }
#variants-card th { padding:8px 10px; text-align:left; color:var(--sub); font-size:.73rem; letter-spacing:.06em; text-transform:uppercase; border-bottom:1px solid var(--border); white-space:nowrap; }
#variants-card td { padding:7px 10px; border-bottom:1px solid var(--border); font-family:monospace; white-space:nowrap; }
#variants-card tr:last-child td { border-bottom:none; }
.gt-row td { color:var(--green); }
.best-row { background:rgba(100,180,255,.07); }
.row-label { font-family:sans-serif; font-size:.82rem; color:var(--text); }
.err-good{color:var(--green)} .err-ok{color:var(--yellow)} .err-bad{color:var(--red)}

/* ── image tabs ── */
.img-tabs { display:flex; gap:6px; margin-bottom:10px; }
.tab-btn { background:#1e1e35; border:1px solid var(--border2); border-radius:6px; color:var(--sub); padding:5px 12px; font-size:.8rem; cursor:pointer; transition:.15s; }
.tab-btn.active,.tab-btn:hover { background:#2a2a50; color:var(--text); border-color:var(--purple); }
.img-panel { display:none; }
.img-panel.active { display:block; }
.img-panel img, .img-panel canvas { max-width:100%; border-radius:8px; }

/* ── raw response ── */
pre { font-size:.73rem; color:#94a3b8; white-space:pre-wrap; word-break:break-all; max-height:180px; overflow-y:auto; background:#111125; border-radius:6px; padding:10px; margin-top:8px; }
details summary { cursor:pointer; font-size:.82rem; color:var(--sub); padding:4px 0; user-select:none; }
details summary:hover { color:var(--text); }

/* ── count badge ── */
.count-badge { font-size:.73rem; background:#1e1e35; border:1px solid var(--border2); border-radius:12px; padding:2px 9px; color:var(--sub); }

/* ── no-selection placeholder ── */
.placeholder { color:var(--sub); font-size:.88rem; text-align:center; padding:40px 20px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>In-Set Data Portal</h1>
  <p class="subtitle">Browse val set · ground-truth from annotations · compare v6 / MLP / base</p>

  <div class="main-grid">

    <!-- ── LEFT: sample browser ── -->
    <div>
      <div class="card" style="padding-bottom:12px">
        <div class="card-title">Sample Browser <span id="total-count" class="count-badge"></span></div>
        <div class="search-bar">
          <input id="search-input" type="text" placeholder="Search object name…" oninput="filterSamples()">
          <select id="ds-filter" onchange="filterSamples()">
            <option value="">All datasets</option>
          </select>
        </div>
        <div id="sample-list"></div>
        <div class="pager">
          <button id="prev-btn" onclick="changePage(-1)" disabled>‹ Prev</button>
          <span id="page-info"></span>
          <button id="next-btn" onclick="changePage(+1)">Next ›</button>
        </div>
        <button class="rnd-btn" onclick="pickRandom()">⚄ Random sample</button>
      </div>

      <!-- model options -->
      <div class="card">
        <div class="card-title">Model Options</div>
        <div class="opt-row">
          <div class="opt-info">
            <div class="t-label">MLP Correction</div>
            <div class="t-desc">Apply residual correction MLP on top of v6</div>
          </div>
          <label class="toggle-switch">
            <input type="checkbox" id="opt-mlp" checked>
            <span class="slider"></span>
          </label>
        </div>
        <div class="opt-row">
          <div class="opt-info">
            <div class="t-label">Run Base Model</div>
            <div class="t-desc">Also run untuned Qwen3-VL (2× slower)</div>
          </div>
          <label class="toggle-switch">
            <input type="checkbox" id="opt-base">
            <span class="slider"></span>
          </label>
        </div>
        <button id="run-btn" disabled onclick="runPredict()">Run Model</button>
      </div>
    </div>

    <!-- ── RIGHT: preview + results ── -->
    <div>
      <!-- sample info / preview -->
      <div class="card" id="preview-card">
        <div class="card-title" id="preview-title">Select a sample</div>
        <div id="preview-content">
          <p class="placeholder">Click a sample on the left to preview it.</p>
        </div>
      </div>

      <!-- spinner -->
      <div id="spinner">
        <div class="dot-pulse"><span></span><span></span><span></span></div>
        <p style="margin-top:10px;font-size:.87rem">Running model inference…</p>
      </div>

      <!-- results -->
      <div id="results" style="display:none">

        <!-- comparison banner -->
        <div class="card" id="cmp-card" style="display:none">
          <div class="card-title">Comparison — GT vs Best Prediction</div>
          <div id="cmp-banner" class="cmp-banner">
            <div class="cmp-headline" id="cmp-headline"></div>
            <div class="cmp-grid"    id="cmp-grid"></div>
          </div>
        </div>

        <!-- all-variants table -->
        <div class="card" id="variants-card" style="display:none">
          <div class="card-title">All Predictions vs Ground Truth</div>
          <div style="overflow-x:auto">
            <table>
              <thead id="variants-thead"></thead>
              <tbody id="variants-tbody"></tbody>
            </table>
          </div>
        </div>

        <!-- side-by-side GT / model -->
        <div class="card">
          <div class="card-title">Prediction Detail</div>
          <div class="side-by-side">
            <div class="result-box">
              <div class="box-title" style="color:var(--green)">Ground Truth (JSONL)</div>
              <div id="gt-body"></div>
            </div>
            <div class="result-box">
              <div class="box-title blue" id="model-box-title">Model Prediction</div>
              <div id="model-body"></div>
            </div>
          </div>
          <div id="raw-model-wrap" style="margin-top:10px;display:none">
            <details>
              <summary>Raw v6 output (before MLP)</summary>
              <div id="raw-model-body" style="margin-top:8px"></div>
            </details>
          </div>
        </div>

        <!-- image tabs -->
        <div class="card">
          <div class="card-title">Visualisation</div>
          <div class="img-tabs">
            <button class="tab-btn active" onclick="showTab('annotated')">Annotated</button>
            <button class="tab-btn" onclick="showTab('original')">Original</button>
            <button class="tab-btn" onclick="showTab('canvas')">3D viz</button>
          </div>
          <div class="img-panel active" id="tab-annotated"><img id="annotated-img" src="" alt="annotated"></div>
          <div class="img-panel"        id="tab-original" ><img id="original-img"  src="" alt="original"></div>
          <div class="img-panel"        id="tab-canvas"   ><canvas id="viz-canvas" width="840" height="520"></canvas></div>
        </div>

        <!-- raw response -->
        <div class="card">
          <div class="card-title">Raw Model Response</div>
          <details>
            <summary>Show response text</summary>
            <pre id="raw-response-text"></pre>
          </details>
        </div>

      </div><!-- #results -->
    </div><!-- right col -->
  </div><!-- main-grid -->
</div>

<script>
// ── state ─────────────────────────────────────────────────────────────────────
let ALL_SAMPLES = [];
let filtered    = [];
let page        = 0;
const PER_PAGE  = 60;
let selectedIdx = null;
let selectedRow = null;   // {idx, obj1, obj2, dataset, ...}
let previewData = null;   // response from /api/sample/<idx>

// ── bootstrap ─────────────────────────────────────────────────────────────────
(async () => {
  // health check
  const h = await fetch('/health').then(r=>r.json());
  if (!h.mlp_available) {
    const cb = document.getElementById('opt-mlp');
    cb.checked = false; cb.disabled = true;
    cb.closest('.opt-row').querySelector('.t-desc').textContent =
      'MLP checkpoint not found — unavailable';
  }
  document.getElementById('total-count').textContent = `${h.n_samples} samples`;

  // load sample index
  ALL_SAMPLES = await fetch('/api/samples').then(r=>r.json());

  // build dataset filter
  const datasets = [...new Set(ALL_SAMPLES.map(s=>s.dataset))].sort();
  const sel = document.getElementById('ds-filter');
  datasets.forEach(d => {
    const opt = document.createElement('option'); opt.value = d; opt.textContent = d;
    sel.appendChild(opt);
  });

  filterSamples();
})();

// ── filtering + pagination ────────────────────────────────────────────────────
function filterSamples() {
  const q  = document.getElementById('search-input').value.trim().toLowerCase();
  const ds = document.getElementById('ds-filter').value;
  filtered = ALL_SAMPLES.filter(s => {
    const matchQ  = !q || s.obj1.toLowerCase().includes(q) || s.obj2.toLowerCase().includes(q);
    const matchDs = !ds || s.dataset === ds;
    return matchQ && matchDs;
  });
  page = 0;
  renderList();
}

function changePage(delta) {
  const maxPage = Math.max(0, Math.ceil(filtered.length / PER_PAGE) - 1);
  page = Math.max(0, Math.min(maxPage, page + delta));
  renderList();
}

function renderList() {
  const listEl = document.getElementById('sample-list');
  const start  = page * PER_PAGE;
  const slice  = filtered.slice(start, start + PER_PAGE);
  const total  = filtered.length;

  listEl.innerHTML = slice.map(s => `
    <div class="sample-item ${s.idx === selectedIdx ? 'active' : ''}"
         onclick="selectSample(${s.idx})">
      <div class="si-obj">${s.obj1} → ${s.obj2}</div>
      <div class="si-meta">${s.dataset} · scene ${s.scene_id} · img ${s.image_id}</div>
    </div>`).join('') || '<div style="padding:16px;color:var(--muted);font-size:.85rem">No matches.</div>';

  const maxPage = Math.max(0, Math.ceil(total / PER_PAGE) - 1);
  document.getElementById('page-info').textContent =
    `${start+1}–${Math.min(start+PER_PAGE, total)} / ${total}`;
  document.getElementById('prev-btn').disabled = page === 0;
  document.getElementById('next-btn').disabled = page >= maxPage;
}

function pickRandom() {
  if (ALL_SAMPLES.length === 0) return;
  const s = ALL_SAMPLES[Math.floor(Math.random() * ALL_SAMPLES.length)];
  selectSample(s.idx);
}

// ── select sample ─────────────────────────────────────────────────────────────
async function selectSample(idx) {
  selectedIdx = idx;
  selectedRow = ALL_SAMPLES.find(s => s.idx === idx);
  renderList();

  document.getElementById('preview-title').textContent =
    `${selectedRow.obj1} → ${selectedRow.obj2}`;
  document.getElementById('preview-content').innerHTML =
    '<p style="color:var(--sub);font-size:.83rem;padding:10px 0">Loading image…</p>';
  document.getElementById('run-btn').disabled = true;

  const data = await fetch(`/api/sample/${idx}`).then(r=>r.json());
  if (data.error) {
    document.getElementById('preview-content').innerHTML =
      `<p style="color:var(--red);font-size:.85rem">${data.error}</p>`;
    return;
  }
  previewData = data;

  const gt = data.gt;
  document.getElementById('preview-content').innerHTML = `
    <img id="preview-img" src="data:image/jpeg;base64,${data.img_b64}" alt="preview">
    <div class="gt-box">
      <div class="box-title">Ground Truth</div>
      ${poseBlock(gt)}
    </div>
    <div style="font-size:.78rem;color:var(--sub)">
      Dataset: <strong style="color:var(--text)">${data.dataset}</strong>
      &nbsp;·&nbsp; Scene: ${data.scene_id}
      &nbsp;·&nbsp; Image: ${data.image_id}
      &nbsp;·&nbsp; fx=${data.camera_K[0].toFixed(1)}, fy=${data.camera_K[4].toFixed(1)}
    </div>`;

  document.getElementById('results').style.display = 'none';
  document.getElementById('run-btn').disabled = false;
}

// ── run model ─────────────────────────────────────────────────────────────────
async function runPredict() {
  if (selectedIdx === null || previewData === null) return;
  document.getElementById('run-btn').disabled = true;
  document.getElementById('spinner').style.display = 'block';
  document.getElementById('results').style.display = 'none';

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        idx:            selectedIdx,
        use_mlp:        document.getElementById('opt-mlp').checked,
        run_base:       document.getElementById('opt-base').checked,
        max_new_tokens: 512,
        conf_scale:     0.05,
      }),
    });
    const data = await res.json();
    renderResults(data);
  } catch(e) {
    alert('Request failed: ' + e);
  } finally {
    document.getElementById('run-btn').disabled = false;
    document.getElementById('spinner').style.display = 'none';
  }
}

// ── helpers ───────────────────────────────────────────────────────────────────
const TAB_NAMES = ['annotated','original','canvas'];
function showTab(name) {
  document.querySelectorAll('.tab-btn').forEach((b,i) =>
    b.classList.toggle('active', TAB_NAMES[i] === name));
  document.querySelectorAll('.img-panel').forEach(p => p.classList.remove('active'));
  document.getElementById('tab-'+name).classList.add('active');
}

function vec3(arr) {
  return '[' + arr.map(v => (v>=0?'+':'')+v.toFixed(3)).join(', ') + '] m';
}
function kv(k, vHtml) {
  return `<div class="kv"><span class="k">${k}</span><span class="v">${vHtml}</span></div>`;
}
function poseBlock(d) {
  return kv('Obj 1 (x,y,z)', vec3(d.obj1_m))
       + kv('Obj 2 (x,y,z)', vec3(d.obj2_m))
       + kv('Vector 1→2',    vec3(d.vector_m))
       + '<div class="divider"></div>'
       + `<div class="kv"><span class="k">Distance</span>
            <span class="v dist-v">${(d.distance_m*100).toFixed(1)} cm</span></div>`;
}
function errColor(e) { return e < 3 ? 'green' : e < 8 ? 'yellow' : 'red'; }

// ── render results ────────────────────────────────────────────────────────────
function renderResults(data) {
  document.getElementById('results').style.display = 'block';

  if (data.error) {
    document.getElementById('model-box-title').textContent = 'Error';
    document.getElementById('model-box-title').style.color = 'var(--red)';
    document.getElementById('model-body').innerHTML =
      `<p style="color:var(--red);font-size:.85rem">${data.error}</p>`;
    return;
  }

  // Images
  document.getElementById('annotated-img').src = 'data:image/jpeg;base64,' + data.annotated_b64;
  if (previewData)
    document.getElementById('original-img').src = 'data:image/jpeg;base64,' + previewData.img_b64;

  // GT box
  document.getElementById('gt-body').innerHTML =
    data.gt ? poseBlock(data.gt) : '<p style="color:var(--muted)">N/A</p>';

  // Best model prediction
  const mc = data.model_corrected, mr = data.model_raw;
  const best = mc || mr;
  const titleEl = document.getElementById('model-box-title');
  const bodyEl  = document.getElementById('model-body');

  let confBadge = '';
  if (mc && mc.confidence != null) {
    const cls = mc.confidence >= 70 ? 'err-good' : mc.confidence >= 40 ? 'err-ok' : 'err-bad';
    confBadge = ` <span class="${cls}" style="font-size:.8rem">(${mc.confidence}%)</span>`;
  }

  if (mc) {
    titleEl.className = 'box-title'; titleEl.style.color = '#c084fc';
    titleEl.innerHTML = 'v6 + MLP' + confBadge;
    bodyEl.innerHTML  = poseBlock(mc);
  } else if (mr) {
    titleEl.className = 'box-title blue'; titleEl.style.color = '';
    titleEl.innerHTML = 'v6 raw';
    bodyEl.innerHTML  = poseBlock(mr);
  } else {
    titleEl.style.color = 'var(--red)';
    titleEl.innerHTML = 'Parse failed';
    bodyEl.innerHTML = `<pre style="max-height:80px">${data.raw_response||''}</pre>`;
  }

  if (mc && mr) {
    document.getElementById('raw-model-wrap').style.display = 'block';
    document.getElementById('raw-model-wrap').querySelector('summary').textContent =
      'Raw v6 (before MLP)';
    document.getElementById('raw-model-body').innerHTML =
      `<div class="result-box" style="background:#111125">${poseBlock(mr)}</div>`;
  } else {
    document.getElementById('raw-model-wrap').style.display = 'none';
  }

  // Comparison banner
  const cmpCard = document.getElementById('cmp-card');
  if (data.comparison && data.gt) {
    cmpCard.style.display = 'block';
    const c  = data.comparison;
    const ve = c.vec_cm;
    const grade = ve < 3 ? 'good' : ve < 8 ? 'ok' : 'poor';
    document.getElementById('cmp-banner').className = 'cmp-banner ' + grade;
    document.getElementById('cmp-headline').textContent =
      (ve < 3 ? '✓ Excellent' : ve < 8 ? '~ Acceptable' : '✗ Poor') +
      ` — vector L2 error: ${ve.toFixed(1)} cm`;
    document.getElementById('cmp-grid').innerHTML = [
      {label:'Vec L2 err',   val: c.vec_cm},
      {label:'Dist err',     val: c.dist_cm},
      {label:'Δvec x',       val: Math.abs(c.vec_x)},
      {label:'Δvec y',       val: Math.abs(c.vec_y)},
      {label:'Δvec z',       val: Math.abs(c.vec_z)},
      {label:'Angle err',    val: c.angle_deg, unit:'°'},
    ].map(m => `<div class="cmp-cell">
      <div class="metric">${m.label}</div>
      <div class="val ${errColor(m.val)}">${m.val!=null?m.val.toFixed(1)+' '+(m.unit||'cm'):'—'}</div>
    </div>`).join('');
  } else {
    cmpCard.style.display = 'none';
  }

  // Variants table
  renderVariantsTable(data);

  // Raw response
  let respText = data.raw_response || '';
  if (data.base_response) respText += '\n\n── Base model ──\n' + data.base_response;
  document.getElementById('raw-response-text').textContent = respText;

  // Canvas viz
  if (best) drawViz(data);
  showTab('annotated');
}

// ── all-variants table ────────────────────────────────────────────────────────
function renderVariantsTable(data) {
  const card = document.getElementById('variants-card');
  const av   = data.all_variants;
  if (!av) { card.style.display='none'; return; }

  const ORDER = ['base','raw','corrected'];
  const variants = ORDER.map(k => ({key:k,...av[k]})).filter(v=>v.data);
  if (variants.length < 1) { card.style.display='none'; return; }
  card.style.display = 'block';

  const gt = data.gt;

  let bestKey = null, bestVec = Infinity;
  variants.forEach(v => {
    if (v.err && v.err.vec_cm < bestVec) { bestVec=v.err.vec_cm; bestKey=v.key; }
  });

  function ecls(val) { return val==null?'':val<3?'err-good':val<8?'err-ok':'err-bad'; }
  function td(val,cls='') {
    return val!=null ? `<td class="${cls}">${val.toFixed(1)}</td>` : '<td>—</td>';
  }
  function signedTd(val) {
    if (val==null) return '<td>—</td>';
    const abs=Math.abs(val), c=abs<2?'err-good':abs<5?'err-ok':'err-bad';
    return `<td class="${c}">${(val>=0?'+':'')+val.toFixed(1)}</td>`;
  }
  function angleTd(val) {
    if (val==null) return '<td>—</td>';
    const c=val<5?'err-good':val<15?'err-ok':'err-bad';
    return `<td class="${c}">${val.toFixed(1)}°</td>`;
  }

  document.getElementById('variants-thead').innerHTML =
    `<tr><th class="row-label">Variant</th><th>Obj1 z</th><th>Obj2 z</th>
     <th>Dist (cm)</th><th>Δx</th><th>Δy</th><th>Δz</th>
     <th>Vec L2</th><th>Dist err</th><th>Angle</th></tr>`;

  let rows = '';
  if (gt) {
    rows += `<tr class="gt-row">
      <td class="row-label">✓ GT</td>
      <td>${(gt.obj1_m[2]*100).toFixed(1)}</td>
      <td>${(gt.obj2_m[2]*100).toFixed(1)}</td>
      <td>${gt.distance_cm.toFixed(1)}</td>
      <td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td>
    </tr>`;
  }
  variants.forEach(v => {
    const d=v.data, e=v.err, isBest=v.key===bestKey;
    rows += `<tr class="${isBest?'best-row':''}">
      <td class="row-label">${v.label}${isBest?' ★':''}</td>
      <td>${(d.obj1_m[2]*100).toFixed(1)}</td>
      <td>${(d.obj2_m[2]*100).toFixed(1)}</td>
      <td>${d.distance_cm.toFixed(1)}</td>
      ${signedTd(e?.vec_x)}${signedTd(e?.vec_y)}${signedTd(e?.vec_z)}
      ${td(e?.vec_cm, ecls(e?.vec_cm))}
      ${td(e?.dist_cm, ecls(e?.dist_cm))}
      ${angleTd(e?.angle_deg)}
    </tr>`;
  });
  document.getElementById('variants-tbody').innerHTML = rows;
}

// ── canvas 3D viz ─────────────────────────────────────────────────────────────
function drawViz(data) {
  const canvas = document.getElementById('viz-canvas');
  const ctx    = canvas.getContext('2d');
  const CW = canvas.width, CH = canvas.height;
  ctx.clearRect(0,0,CW,CH);

  const bg = new Image();
  bg.onload = () => {
    const scale = Math.min(CW/bg.width, CH/bg.height);
    const iw=bg.width*scale, ih=bg.height*scale;
    const ox=(CW-iw)/2, oy=(CH-ih)/2;
    ctx.drawImage(bg,ox,oy,iw,ih);

    const K  = data.camera_K;
    const fx = K[0], fy = K[4], cx = K[2], cy = K[5];
    const iW = bg.width, iH = bg.height;

    function project(p) {
      const xi = fx*p[0]/p[2]+cx, yi = fy*p[1]/p[2]+cy;
      return [ox+xi*scale, oy+yi*scale];
    }
    function dotR(z) { return Math.round(Math.max(6,18-Math.min(1,Math.max(0,(z-0.3)/0.9))*12)); }
    function dot(pos,color,label) {
      if (!pos||pos[2]<=0) return;
      const [px,py]=project(pos), r=dotR(pos[2]);
      ctx.beginPath(); ctx.arc(px,py,r,0,Math.PI*2);
      ctx.fillStyle=color; ctx.globalAlpha=.85; ctx.fill();
      ctx.globalAlpha=1; ctx.strokeStyle='#fff'; ctx.lineWidth=2; ctx.stroke();
      ctx.fillStyle='#fff'; ctx.font=`bold ${Math.max(9,r-2)}px sans-serif`;
      ctx.textAlign='center'; ctx.textBaseline='middle';
      ctx.fillText(label,px,py);
    }
    function arrow(a,b,color) {
      if (!a||!b||a[2]<=0||b[2]<=0) return;
      const [x1,y1]=project(a), [x2,y2]=project(b);
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2);
      ctx.strokeStyle=color; ctx.lineWidth=3; ctx.setLineDash([]); ctx.stroke();
      const ang=Math.atan2(y2-y1,x2-x1), al=14, aw=.4;
      ctx.beginPath(); ctx.moveTo(x2,y2);
      ctx.lineTo(x2-al*Math.cos(ang-aw),y2-al*Math.sin(ang-aw));
      ctx.lineTo(x2-al*Math.cos(ang+aw),y2-al*Math.sin(ang+aw));
      ctx.closePath(); ctx.fillStyle=color; ctx.fill();
    }

    const COLORS = {gt:'#22c55e', raw:'#60a5fa', corrected:'#c084fc', base:'#4ade80'};
    const LABELS = {gt:'GT', raw:'v6', corrected:'MLP', base:'base'};
    const sources = [];
    if (data.gt)              sources.push({key:'gt',       d:data.gt});
    if (data.base_model)      sources.push({key:'base',     d:data.base_model});
    if (data.model_raw)       sources.push({key:'raw',      d:data.model_raw});
    if (data.model_corrected) sources.push({key:'corrected',d:data.model_corrected});

    sources.forEach(({key,d}) => {
      const c = COLORS[key], lbl = LABELS[key];
      dot(d.obj1_m, c, lbl+'1');
      dot(d.obj2_m, c, lbl+'2');
      arrow(d.obj1_m, d.obj2_m, c);
    });

    // Legend
    let lx=ox+10, ly=oy+10;
    sources.forEach(({key}) => {
      const c=COLORS[key], lbl=LABELS[key];
      ctx.fillStyle='rgba(0,0,0,.6)'; ctx.fillRect(lx-4,ly-4,110,22);
      ctx.fillStyle=c; ctx.fillRect(lx,ly+3,14,14);
      ctx.fillStyle='#fff'; ctx.font='12px sans-serif';
      ctx.textAlign='left'; ctx.textBaseline='top';
      ctx.fillText(lbl, lx+18, ly+3);
      ly+=26;
    });
  };
  bg.src = previewData ? 'data:image/jpeg;base64,'+previewData.img_b64 : '';
}
</script>
</body>
</html>"""

@app.route("/")
def index():
    return HTML_PAGE

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5008)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    print(f"\nIn-Set Data Portal → http://localhost:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False)
