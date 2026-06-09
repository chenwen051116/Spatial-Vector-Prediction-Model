#!/usr/bin/env python3
"""
v6 Model Demo Portal — no AprilTag, just model predictions with all tuning controls.

Usage:
    venv_qwen3/bin/python3 demo_v6_portal.py [--port 5008]
"""

import os, sys, json, math, base64, traceback, argparse
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

import cv2
import numpy as np

from pathlib import Path
from io import BytesIO

import numpy as np
import torch
from PIL import Image, ExifTags
from flask import Flask, request, jsonify

PROJECT    = Path(__file__).parent
V6_ADAPTER = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"
MLP_CKPT   = PROJECT / "correction_mlp/checkpoints_v6/best.pt"
MLP_NORM   = PROJECT / "correction_mlp/data/norm_stats.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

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
mlp_model     = None
mlp_norm      = None
mlp_available = False

sys.path.insert(0, str(PROJECT / "correction_mlp"))
from collect_data import find_number_char_spans, char_spans_to_token_indices, get_10_values_from_json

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
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


IPHONE13MINI_FL35 = 26.0

def get_camera_K(pil_img):
    W, H = pil_img.size
    fl35 = IPHONE13MINI_FL35
    try:
        exif = pil_img._getexif() or {}
        tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        if "FocalLengthIn35mmFilm" in tags:
            fl35 = float(tags["FocalLengthIn35mmFilm"])
    except Exception:
        pass
    sensor_dim = 36.0 if W >= H else 24.0
    img_dim    = W    if W >= H else H
    f = fl35 * img_dim / sensor_dim
    return f, f, W / 2.0, H / 2.0


_VARIANT_COLORS = {
    "raw":       (255, 130,  50),
    "corrected": (200,  80, 255),
    "anchored":  ( 40, 200, 255),
    "base":      ( 80, 220, 120),
}


def draw_vector_overlay(pil_img, all_variants, anchor_frac=None):
    """
    Draw one arrow per active variant, centered at the vector midpoint.

    The arrow runs from  proj(center − vec/2)  to  proj(center + vec/2),
    so its midpoint sits at the anchor center — making visual comparison
    of direction and length straightforward regardless of absolute position.

    anchor_frac: (fx, fy) in [0,1] — user-clicked CENTER pixel.
                 If None, uses the model's predicted (obj1+obj2)/2 as center.
    Returns 'data:image/jpeg;base64,...' or None.
    """
    W, H = pil_img.size
    fx, fy, cx, cy = get_camera_K(pil_img)
    arr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def proj(pt_m):
        x, y, z = pt_m
        if z <= 0: return None
        px = int(round(fx * x / z + cx))
        py = int(round(fy * y / z + cy))
        return (px, py) if (0 <= px < W and 0 <= py < H) else None

    drew_any = False
    for key in ["base", "raw", "corrected", "anchored"]:
        info = all_variants.get(key, {})
        data = info.get("data")
        if not data:
            continue
        color = _VARIANT_COLORS.get(key, (200, 200, 200))
        label = info.get("label", key)
        obj1  = data["obj1_m"]
        obj2  = data["obj2_m"]
        vec   = data["vector_m"]

        # ── Vector center in 3D ───────────────────────────────────────────────
        if anchor_frac is not None:
            # User clicked the center on the image
            apx  = int(round(anchor_frac[0] * W))
            apy  = int(round(anchor_frac[1] * H))
            z_c  = (obj1[2] + obj2[2]) / 2          # avg predicted depth
            ctr3d = [(apx - cx) / fx * z_c,
                     (apy - cy) / fy * z_c,
                     z_c]
        else:
            # Auto: predicted midpoint between obj1 and obj2
            ctr3d = [(obj1[i] + obj2[i]) / 2 for i in range(3)]

        # ── Arrow endpoints: center ± vec/2 ──────────────────────────────────
        p_start = proj([ctr3d[i] - vec[i] / 2 for i in range(3)])
        p_end   = proj([ctr3d[i] + vec[i] / 2 for i in range(3)])
        p_ctr   = proj(ctr3d)

        if p_start is None or p_end is None:
            continue

        # Draw
        dx = p_end[0] - p_start[0]; dy = p_end[1] - p_start[1]
        alen = math.sqrt(dx * dx + dy * dy)
        tip  = max(0.05, min(0.35, 25.0 / (alen + 1e-6)))
        cv2.arrowedLine(arr, p_start, p_end, color, 3, tipLength=tip,
                        line_type=cv2.LINE_AA)
        # Small white center dot
        if p_ctr:
            cv2.circle(arr, p_ctr, 5, (255, 255, 255), -1)
        # Label near tip
        tw = len(label) * 9 + 8
        cv2.rectangle(arr, (p_end[0]+4, p_end[1]-18),
                      (p_end[0]+4+tw, p_end[1]+4), (0, 0, 0), -1)
        cv2.putText(arr, label, (p_end[0]+6, p_end[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        drew_any = True

    if not drew_any:
        return None
    _, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def parse3(v):
    if not isinstance(v, list) or len(v) != 3:
        return None
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        return None


def extract_json(text: str):
    import re
    fenced = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    j0 = text.find("{"); j1 = text.rfind("}") + 1
    if j0 < 0 or j1 <= j0:
        return None, "No JSON object found"
    candidate = text[j0:j1]
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError:
        for s in range(len(text)):
            if text[s] != '{':
                continue
            for e in range(len(text), s, -1):
                if text[e - 1] != '}':
                    continue
                try:
                    return json.loads(text[s:e]), None
                except json.JSONDecodeError:
                    continue
        return None, f"JSON parse failed — raw: {candidate[:200]}"


def build_question(obj1: str, obj2: str, ref_depth_cm: float | None = None) -> str:
    depth_hint = ""
    if ref_depth_cm and ref_depth_cm > 0:
        depth_hint = (
            f' Note: the objects are approximately {ref_depth_cm:.0f} cm'
            f' ({ref_depth_cm / 100:.2f} m) from the camera.'
        )
    return (
        f'In the image, where is the "{obj1}" and where is the "{obj2}" '
        f"in camera space (meters)?{depth_hint} "
        f"Return JSON with keys: object_1_name, object_2_name, "
        f"object_1_translation_m [x,y,z], object_2_translation_m [x,y,z], "
        f"vector_object_1_to_2_m [x,y,z], distance_m."
    )


def build_question_base(obj1: str, obj2: str, ref_depth_cm: float | None = None) -> str:
    depth_hint = ""
    if ref_depth_cm and ref_depth_cm > 0:
        depth_hint = (
            f' The objects are approximately {ref_depth_cm:.0f} cm'
            f' ({ref_depth_cm / 100:.2f} m) from the camera.'
        )
    return (
        f'Look at this image carefully.{depth_hint} '
        f'Estimate the 3D position of the "{obj1}" and the "{obj2}" '
        f'in camera coordinates (x = right, y = down, z = forward depth), all in metres. '
        f'Then compute the vector from "{obj1}" to "{obj2}" and the Euclidean distance.\n\n'
        f'Output ONLY valid JSON matching this schema — use your own estimated values from the image:\n'
        f'{{"object_1_name": string, "object_2_name": string, '
        f'"object_1_translation_m": [x1,y1,z1], "object_2_translation_m": [x2,y2,z2], '
        f'"vector_object_1_to_2_m": [vx,vy,vz], "distance_m": d}}'
    )


def z_anchor(pred: dict, ref_depth_m: float) -> dict:
    p1 = pred["obj1_m"]; p2 = pred["obj2_m"]
    mean_z = (p1[2] + p2[2]) / 2.0
    if mean_z <= 0:
        return pred
    s  = ref_depth_m / mean_z
    q1 = [p1[i] * s for i in range(3)]
    q2 = [p2[i] * s for i in range(3)]
    vec  = [q2[i] - q1[i] for i in range(3)]
    dist = math.sqrt(sum(v ** 2 for v in vec))
    return {
        "obj1_m":      [round(x, 4) for x in q1],
        "obj2_m":      [round(x, 4) for x in q2],
        "vector_m":    [round(x, 4) for x in vec],
        "distance_m":   round(dist, 4),
        "distance_cm":  round(dist * 100, 2),
        "anchor_scale": round(s, 4),
    }


def apply_mlp(hidden_tensor, conf_scale: float = 0.05):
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


def run_model(pil_img, obj1, obj2, max_new_tokens=512, do_sample=False,
              temperature=1.0, ref_depth_cm=None):
    question = build_question(obj1, obj2, ref_depth_cm)
    messages = [{"role": "user", "content": [
        {"type": "text",  "text": question},
        {"type": "image", "image": pil_img},
    ]}]
    text   = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)
    inputs = tokenizer(text=text, images=[pil_img], return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    captured_hs = []
    def _hook(module, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if hs is not None:
            captured_hs.append(hs[:, -1, :].detach().cpu().float())
    handle = model.base_model.model.language_model.layers[-1].register_forward_hook(_hook)

    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, use_cache=True)
    if do_sample:
        gen_kwargs["temperature"] = temperature

    with torch.no_grad():
        gen_ids = model.generate(**inputs, **gen_kwargs)
    handle.remove()

    response_new = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
    response_full = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
    print(f"[v6 prompt_len={prompt_len}] response_new={repr(response_new[:300])}")

    search_in = response_new if response_new.strip() else response_full
    pred, json_err = extract_json(search_in)
    if pred is None:
        return None, None, search_in, json_err

    hidden_tensor = None
    if mlp_model is not None and captured_hs:
        try:
            gen_hs_t  = torch.cat(captured_hs, dim=0)
            pred_vals = get_10_values_from_json(pred)
            if pred_vals is not None:
                resp_enc = tokenizer(text=response_new, return_offsets_mapping=True,
                                     return_tensors="pt", add_special_tokens=False)
                offsets    = resp_enc["offset_mapping"][0]
                json_start = response_new.find("{")
                if json_start >= 0:
                    spans  = find_number_char_spans(response_new, json_start, pred_vals)
                    if spans is not None:
                        groups = char_spans_to_token_indices(spans, offsets, 0)
                        if len(groups) == 10 and all(len(g) > 0 for g in groups):
                            vecs = []
                            for g in groups:
                                gt = torch.tensor(g, dtype=torch.long)
                                gt = gt[gt < gen_hs_t.shape[0]]
                                if len(gt) > 0:
                                    vecs.append(gen_hs_t[gt].mean(0))
                            if len(vecs) == 10:
                                hidden_tensor = torch.stack(vecs, 0).unsqueeze(0)
        except Exception as ex:
            print(f"Hidden-state extraction warning: {ex}")

    return pred, hidden_tensor, response_new, None


def run_base_model(pil_img, obj1, obj2, max_new_tokens=512, do_sample=False,
                   temperature=1.0, ref_depth_cm=None):
    question = build_question_base(obj1, obj2, ref_depth_cm)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": pil_img},
        {"type": "text",  "text": question},
    ]}]
    text   = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)
    inputs = tokenizer(text=text, images=[pil_img], return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, use_cache=True)
    if do_sample:
        gen_kwargs["temperature"] = temperature

    with model.disable_adapter():
        with torch.no_grad():
            gen_ids = model.generate(**inputs, **gen_kwargs)

    response_new  = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
    response_full = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
    search_in = response_new if response_new.strip() else response_full
    print(f"[base_model raw output] {repr(search_in[:500])}")
    pred, json_err = extract_json(search_in)
    if pred is None:
        return None, search_in, json_err
    return pred, response_new, None


# ── HTML page ─────────────────────────────────────────────────────────────────
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>v6 Spatial Model Demo</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e8eaf0; min-height: 100vh; }

  header {
    background: linear-gradient(135deg, #1a1d2e 0%, #16213e 100%);
    border-bottom: 1px solid #2a2d3e;
    padding: 18px 32px; display: flex; align-items: center; gap: 16px;
  }
  header h1 { font-size: 1.4rem; font-weight: 700; color: #7c83fd; letter-spacing: .5px; }
  header .badge { background: #7c83fd22; border: 1px solid #7c83fd55; color: #7c83fd;
    border-radius: 6px; padding: 3px 10px; font-size: .78rem; font-weight: 600; }

  .layout { display: grid; grid-template-columns: 340px 1fr; gap: 20px; padding: 24px 28px; max-width: 1400px; margin: 0 auto; }

  .card { background: #1a1d2e; border: 1px solid #2a2d3e; border-radius: 12px; padding: 20px; }
  .card h2 { font-size: .85rem; font-weight: 700; color: #7c83fd; text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 16px; }

  label { display: block; font-size: .82rem; color: #9ca3af; margin-bottom: 4px; margin-top: 12px; }
  label:first-of-type { margin-top: 0; }
  input[type=text], input[type=number] {
    width: 100%; background: #0f1117; border: 1px solid #2a2d3e; border-radius: 8px;
    color: #e8eaf0; padding: 8px 12px; font-size: .9rem;
  }
  input[type=range] { width: 100%; accent-color: #7c83fd; }

  .mode-btn-group { display: flex; gap: 4px; margin-top: 8px; }
  .mode-btn {
    flex: 1; padding: 6px 8px; border: 1px solid #2a2d3e; border-radius: 7px;
    background: #0f1117; color: #6b7280; font-size: .8rem; font-weight: 600;
    cursor: pointer; transition: all .15s;
  }
  .mode-btn.active  { background: #7c83fd22; border-color: #7c83fd; color: #7c83fd; }
  .mode-btn:hover:not(.active) { border-color: #444; color: #9ca3af; }

  .toggle-row { display: flex; align-items: center; gap: 10px; margin-top: 10px; }
  .toggle-row label { margin: 0; color: #c9d1d9; font-size: .88rem; }
  .toggle { position: relative; display: inline-block; width: 40px; height: 22px; }
  .toggle input { opacity: 0; width: 0; height: 0; }
  .slider-sw { position: absolute; cursor: pointer; inset: 0; background: #2a2d3e;
    border-radius: 22px; transition: .2s; }
  .slider-sw:before { content: ''; position: absolute; width: 16px; height: 16px;
    left: 3px; bottom: 3px; background: #9ca3af; border-radius: 50%; transition: .2s; }
  input:checked + .slider-sw { background: #7c83fd; }
  input:checked + .slider-sw:before { transform: translateX(18px); background: #fff; }

  .slider-val { font-size: .8rem; color: #7c83fd; font-weight: 600; min-width: 36px; text-align: right; }

  .btn-predict {
    width: 100%; margin-top: 20px; padding: 12px; border: none; border-radius: 10px;
    background: linear-gradient(135deg, #7c83fd, #5b62d9); color: #fff;
    font-size: 1rem; font-weight: 700; cursor: pointer; transition: opacity .2s;
  }
  .btn-predict:hover { opacity: .88; }
  .btn-predict:disabled { opacity: .45; cursor: not-allowed; }

  .drop-zone {
    border: 2px dashed #2a2d3e; border-radius: 12px; padding: 32px 16px;
    text-align: center; cursor: pointer; transition: border-color .2s, background .2s;
    margin-bottom: 20px;
  }
  .drop-zone.drag-over { border-color: #7c83fd; background: #7c83fd10; }
  .drop-zone p { color: #6b7280; font-size: .9rem; }
  .drop-zone .icon { font-size: 2.4rem; margin-bottom: 8px; }
  #preview-img { width: 100%; border-radius: 8px; margin-top: 12px; display: none; }

  #status { margin: 12px 0; font-size: .85rem; color: #9ca3af; min-height: 20px; }
  .spinner { display: inline-block; width: 14px; height: 14px;
    border: 2px solid #444; border-top-color: #7c83fd; border-radius: 50%;
    animation: spin .7s linear infinite; vertical-align: middle; margin-right: 6px; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Results */
  #results-area { display: none; }

  .result-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
  .result-block { background: #0f1117; border: 1px solid #2a2d3e; border-radius: 10px; padding: 16px; }
  .result-block h3 { font-size: .8rem; font-weight: 700; color: #7c83fd; text-transform: uppercase;
    letter-spacing: .8px; margin-bottom: 12px; }
  .kv { display: flex; justify-content: space-between; align-items: center;
    padding: 4px 0; border-bottom: 1px solid #1e2130; font-size: .85rem; }
  .kv:last-child { border-bottom: none; }
  .kv .key { color: #9ca3af; }
  .kv .val { color: #e8eaf0; font-weight: 600; font-family: monospace; }

  .conf-pill { display: inline-block; padding: 2px 10px; border-radius: 20px;
    font-size: .8rem; font-weight: 700; }
  .conf-high { background: #14532d44; border: 1px solid #16a34a; color: #4ade80; }
  .conf-mid  { background: #78350f44; border: 1px solid #d97706; color: #fbbf24; }
  .conf-low  { background: #7f1d1d44; border: 1px solid #dc2626; color: #f87171; }

  /* Variants table */
  #variants-card { margin-top: 20px; }
  .variants-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: .85rem; }
  th { background: #0f1117; color: #7c83fd; font-weight: 700; text-transform: uppercase;
    letter-spacing: .6px; padding: 10px 12px; text-align: right; white-space: nowrap; }
  th.row-label { text-align: left; }
  td { padding: 9px 12px; border-bottom: 1px solid #1e2130; text-align: right;
    font-family: monospace; white-space: nowrap; }
  td.row-label { text-align: left; font-family: inherit; font-weight: 600; color: #c9d1d9; }
  tr:last-child td { border-bottom: none; }
  tr.best-row td { background: #7c83fd10; }
  tr.best-row td.row-label { color: #7c83fd; }

  /* Response box */
  #response-box { background: #0f1117; border: 1px solid #2a2d3e; border-radius: 8px;
    padding: 12px; font-family: monospace; font-size: .78rem; color: #6b7280;
    max-height: 140px; overflow-y: auto; white-space: pre-wrap; word-break: break-all;
    margin-top: 12px; }

  .section-title { font-size: .82rem; font-weight: 700; color: #9ca3af;
    text-transform: uppercase; letter-spacing: .8px; margin: 20px 0 10px; }

  .canvas-wrap { background: #0f1117; border: 1px solid #2a2d3e; border-radius: 10px;
    padding: 12px; margin-bottom: 20px; text-align: center; }
  #viz-canvas { max-width: 100%; border-radius: 6px; }

  .err-msg { color: #f87171; background: #7f1d1d22; border: 1px solid #dc262655;
    border-radius: 8px; padding: 12px 16px; font-size: .88rem; margin-top: 12px; }

  .tag-note { font-size: .75rem; color: #6b7280; margin-top: 4px; }
  .divider { border: none; border-top: 1px solid #2a2d3e; margin: 18px 0; }
</style>
</head>
<body>

<header>
  <h1>v6 Spatial Model Demo</h1>
  <span class="badge">Qwen3-VL-8B · LoRA v6</span>
  <span class="badge" id="mlp-badge" style="display:none">+ MLP</span>
</header>

<div class="layout">
  <!-- ── LEFT PANEL ── -->
  <div>
    <div class="card">
      <h2>Image</h2>
      <div class="drop-zone" id="drop-zone">
        <div class="icon">🖼️</div>
        <p>Drop image here or click to upload</p>
        <input type="file" id="file-input" accept="image/*" style="display:none">
      </div>
      <img id="preview-img" alt="preview">
    </div>

    <div class="card" style="margin-top:16px">
      <h2>Objects</h2>
      <label>Object 1 (from)</label>
      <input type="text" id="obj1" value="red coke can" placeholder="e.g. red coke can">
      <label>Object 2 (to)</label>
      <input type="text" id="obj2" value="green coke can" placeholder="e.g. green coke can">
    </div>

    <div class="card" style="margin-top:16px">
      <h2>Parameters</h2>

      <div class="toggle-row">
        <label class="toggle"><input type="checkbox" id="tog-mlp" checked>
          <span class="slider-sw"></span></label>
        <label for="tog-mlp">MLP Correction</label>
      </div>
      <div class="toggle-row">
        <label class="toggle"><input type="checkbox" id="tog-anchor">
          <span class="slider-sw"></span></label>
        <label for="tog-anchor">Z-Anchor (depth scale)</label>
      </div>
      <div class="toggle-row">
        <label class="toggle"><input type="checkbox" id="tog-base">
          <span class="slider-sw"></span></label>
        <label for="tog-base">Base model comparison</label>
      </div>
      <div class="toggle-row">
        <label class="toggle"><input type="checkbox" id="tog-sample">
          <span class="slider-sw"></span></label>
        <label for="tog-sample">Sampling (vs greedy)</label>
      </div>

      <hr class="divider">

      <label>Vector center anchor</label>
      <div class="mode-btn-group">
        <button id="amBtn-model" class="mode-btn active" onclick="setAnchorMode('model')">Model midpoint</button>
        <button id="amBtn-click" class="mode-btn"        onclick="setAnchorMode('click')">Click to set</button>
      </div>
      <p id="anchor-hint" style="font-size:.72rem;color:#6b7280;margin-top:5px;display:none;">
        Click the image to set the vector center — arrow will be drawn through that point
      </p>

      <label>Reference depth (cm) <span class="tag-note">— used for z-anchor when no tag</span></label>
      <input type="number" id="ref-depth" placeholder="e.g. 60" min="1" max="500">

      <label>Max new tokens: <span class="slider-val" id="tok-val">512</span></label>
      <input type="range" id="tok-range" min="256" max="1024" step="64" value="512"
        oninput="document.getElementById('tok-val').textContent=this.value">

      <label>Temperature: <span class="slider-val" id="temp-val">1.0</span></label>
      <input type="range" id="temp-range" min="0.1" max="2.0" step="0.1" value="1.0"
        oninput="document.getElementById('temp-val').textContent=parseFloat(this.value).toFixed(1)">

      <label>Confidence scale: <span class="slider-val" id="conf-val">0.05</span></label>
      <input type="range" id="conf-range" min="0.01" max="0.20" step="0.01" value="0.05"
        oninput="document.getElementById('conf-val').textContent=parseFloat(this.value).toFixed(2)">

      <button class="btn-predict" id="btn-run" onclick="runPrediction()">Run Prediction</button>
      <div id="status"></div>
    </div>
  </div>

  <!-- ── RIGHT PANEL ── -->
  <div>
    <div id="results-area">
      <div class="canvas-wrap" id="img-wrap" style="position:relative;">
        <img id="orig-img" style="max-width:100%; max-height:480px; border-radius:6px;
             display:block;" alt="" onclick="setAnchor(event,this)">
        <div id="anchor-dot" style="position:absolute;width:18px;height:18px;
             border-radius:50%;background:#4ade80;border:2px solid #fff;
             pointer-events:none;transform:translate(-9px,-9px);display:none;
             box-shadow:0 0 6px #4ade8099;"></div>
        <div id="anchor-label" style="position:absolute;font-size:.72rem;
             color:#4ade80;pointer-events:none;background:#0009;
             padding:2px 6px;border-radius:4px;display:none;">center</div>
      </div>

      <div id="err-box" class="err-msg" style="display:none"></div>

      <!-- Variants table -->
      <div class="card" id="variants-card" style="display:none">
        <h2>Variants Comparison</h2>
        <div class="variants-wrap">
          <table>
            <thead id="variants-thead"></thead>
            <tbody id="variants-tbody"></tbody>
          </table>
        </div>
      </div>

      <!-- Vector details -->
      <div class="result-grid" id="detail-grid" style="display:none; margin-top:20px">
        <div class="result-block">
          <h3>Best Prediction</h3>
          <div id="best-kv"></div>
        </div>
        <div class="result-block">
          <h3>Raw Response</h3>
          <div id="response-box"></div>
        </div>
      </div>

      <div id="base-resp-wrap" style="display:none; margin-top:16px">
        <div class="card">
          <h2>Base Model Raw Response</h2>
          <div id="base-response-box" class="response-box"
            style="background:#0f1117;border:1px solid #2a2d3e;border-radius:8px;
                   padding:12px;font-family:monospace;font-size:.78rem;color:#6b7280;
                   max-height:120px;overflow-y:auto;white-space:pre-wrap;word-break:break-all;">
          </div>
        </div>
      </div>
    </div>

    <div id="empty-state" style="text-align:center;padding:80px 20px;color:#4b5563;">
      <div style="font-size:3rem;margin-bottom:16px;">📷</div>
      <p style="font-size:1.1rem;">Upload an image and click Run Prediction</p>
    </div>
  </div>
</div>

<script>
let selectedFile = null;
let anchorFx = null, anchorFy = null;
let anchorMode = 'model'; // 'model' | 'click'

function setAnchorMode(mode) {
  anchorMode = mode;
  document.getElementById('amBtn-model').classList.toggle('active', mode === 'model');
  document.getElementById('amBtn-click').classList.toggle('active', mode === 'click');
  document.getElementById('anchor-hint').style.display = mode === 'click' ? 'block' : 'none';
  const wrap = document.getElementById('img-wrap');
  wrap.style.cursor = mode === 'click' ? 'crosshair' : 'default';
  if (mode === 'model') clearAnchor();
}

function setAnchor(e, img) {
  if (anchorMode !== 'click') return;
  const rect = img.getBoundingClientRect();
  anchorFx = (e.clientX - rect.left) / rect.width;
  anchorFy = (e.clientY - rect.top)  / rect.height;
  const dot = document.getElementById('anchor-dot');
  const lbl = document.getElementById('anchor-label');
  const px  = anchorFx * img.clientWidth;
  const py  = anchorFy * img.clientHeight;
  dot.style.left = px + 'px'; dot.style.top = py + 'px'; dot.style.display = 'block';
  lbl.style.left = (px + 12) + 'px'; lbl.style.top = (py - 10) + 'px'; lbl.style.display = 'block';
}

function clearAnchor() {
  anchorFx = anchorFy = null;
  document.getElementById('anchor-dot').style.display   = 'none';
  document.getElementById('anchor-label').style.display = 'none';
}

// ── MLP badge ─────────────────────────────────────────────────────────────────
fetch('/health').then(r=>r.json()).then(d=>{
  if (d.mlp_available) document.getElementById('mlp-badge').style.display='';
});

// ── Drop zone ─────────────────────────────────────────────────────────────────
const dz = document.getElementById('drop-zone');
const fi = document.getElementById('file-input');
dz.addEventListener('click', () => fi.click());
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag-over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag-over'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});
fi.addEventListener('change', () => { if (fi.files[0]) setFile(fi.files[0]); });

function setFile(f) {
  selectedFile = f;
  const url = URL.createObjectURL(f);
  const prev = document.getElementById('preview-img');
  prev.src = url; prev.style.display = 'block';
  document.getElementById('orig-img').src = url;
}

// ── Prediction ────────────────────────────────────────────────────────────────
async function runPrediction() {
  if (!selectedFile) { alert('Please upload an image first.'); return; }

  const btn = document.getElementById('btn-run');
  const status = document.getElementById('status');
  btn.disabled = true;
  status.innerHTML = '<span class="spinner"></span>Running model…';

  const fd = new FormData();
  fd.append('image',        selectedFile);
  fd.append('object_1',     document.getElementById('obj1').value);
  fd.append('object_2',     document.getElementById('obj2').value);
  fd.append('use_mlp',      document.getElementById('tog-mlp').checked);
  fd.append('use_z_anchor', document.getElementById('tog-anchor').checked);
  fd.append('run_base',     document.getElementById('tog-base').checked);
  fd.append('do_sample',    document.getElementById('tog-sample').checked);
  if (anchorFx != null) { fd.append('anchor_fx', anchorFx); fd.append('anchor_fy', anchorFy); }
  fd.append('max_new_tokens', document.getElementById('tok-range').value);
  fd.append('temperature',    document.getElementById('temp-range').value);
  fd.append('conf_scale',     document.getElementById('conf-range').value);
  fd.append('ref_depth_cm',   document.getElementById('ref-depth').value);

  try {
    const resp = await fetch('/predict', { method: 'POST', body: fd });
    const data = await resp.json();
    btn.disabled = false;
    status.textContent = data.success ? '✓ Done' : '✗ ' + (data.error || 'Error');
    if (data.success || data.all_variants) render(data);
    else showError(data.error || 'Unknown error');
  } catch(e) {
    btn.disabled = false;
    status.textContent = '✗ Request failed: ' + e.message;
    showError(e.message);
  }
}

function showError(msg) {
  document.getElementById('results-area').style.display = 'block';
  document.getElementById('empty-state').style.display  = 'none';
  const eb = document.getElementById('err-box');
  eb.textContent = 'Error: ' + msg; eb.style.display = 'block';
}

function render(data) {
  document.getElementById('results-area').style.display = 'block';
  document.getElementById('empty-state').style.display  = 'none';
  document.getElementById('err-box').style.display      = 'none';
  document.getElementById('detail-grid').style.display  = 'grid';

  if (data.annotated_b64) {
    document.getElementById('orig-img').src = data.annotated_b64;
    // hide the manual anchor dot — it's now baked into the annotated image
    clearAnchor();
  }

  renderVariantsTable(data);
  renderBest(data);

  document.getElementById('response-box').textContent = data.raw_response || '—';

  const brw = document.getElementById('base-resp-wrap');
  if (data.base_raw_response) {
    brw.style.display = 'block';
    document.getElementById('base-response-box').textContent = data.base_raw_response;
  } else {
    brw.style.display = 'none';
  }
}

function renderBest(data) {
  const av = data.all_variants;
  if (!av) return;
  // pick best: anchored > corrected > raw > base
  const pick = ['anchored','corrected','raw','base'].map(k => av[k]).find(v => v && v.data);
  if (!pick) return;
  const d = pick.data;
  const conf = d.confidence;
  let confHtml = '—';
  if (conf != null) {
    const cls = conf >= 70 ? 'conf-high' : conf >= 40 ? 'conf-mid' : 'conf-low';
    confHtml = `<span class="conf-pill ${cls}">${conf.toFixed(1)}%</span>`;
  }
  document.getElementById('best-kv').innerHTML = `
    <div class="kv"><span class="key">Obj 1 (x,y,z) cm</span>
      <span class="val">${d.obj1_m.map(v=>(v*100).toFixed(1)).join(', ')}</span></div>
    <div class="kv"><span class="key">Obj 2 (x,y,z) cm</span>
      <span class="val">${d.obj2_m.map(v=>(v*100).toFixed(1)).join(', ')}</span></div>
    <div class="kv"><span class="key">Vector (x,y,z) cm</span>
      <span class="val">${d.vector_m.map(v=>(v*100).toFixed(1)).join(', ')}</span></div>
    <div class="kv"><span class="key">Distance</span>
      <span class="val">${d.distance_cm.toFixed(1)} cm</span></div>
    <div class="kv"><span class="key">Confidence</span>
      <span class="val">${confHtml}</span></div>
    <div class="kv"><span class="key">Variant</span>
      <span class="val">${pick.label}</span></div>
  `;
}

function renderVariantsTable(data) {
  const card = document.getElementById('variants-card');
  const av   = data.all_variants;
  if (!av) { card.style.display = 'none'; return; }

  const ORDER    = ['base','raw','corrected','anchored'];
  const variants = ORDER.map(k => ({ key: k, ...av[k] })).filter(v => v.data);
  if (variants.length < 1) { card.style.display = 'none'; return; }
  card.style.display = 'block';

  const colLabels = ['Obj1 x','Obj1 y','Obj1 z (cm)','Obj2 x','Obj2 y','Obj2 z (cm)',
                     'Distance (cm)','Vec x','Vec y','Vec z','Confidence'];

  document.getElementById('variants-thead').innerHTML =
    `<tr><th class="row-label">Variant</th>${colLabels.map(l=>`<th>${l}</th>`).join('')}</tr>`;

  function cm(v, digits=1) { return v != null ? `<td>${(v*100).toFixed(digits)}</td>` : '<td>—</td>'; }
  function plain(v, suffix='', digits=1) {
    return v != null ? `<td>${v.toFixed(digits)}${suffix}</td>` : '<td>—</td>';
  }

  let rows = '';
  // find best distance for highlighting
  let bestKey = null, bestDist = Infinity;
  variants.forEach(v => {
    if (v.data && v.data.distance_cm < bestDist) { bestDist = v.data.distance_cm; bestKey = v.key; }
  });

  variants.forEach(v => {
    const d   = v.data;
    const isBest = v.key === bestKey;
    const cls  = isBest ? 'best-row' : '';
    const conf = d.confidence;
    let confTd = '<td>—</td>';
    if (conf != null) {
      const cls2 = conf >= 70 ? 'conf-high' : conf >= 40 ? 'conf-mid' : 'conf-low';
      confTd = `<td><span class="conf-pill ${cls2}">${conf.toFixed(1)}%</span></td>`;
    }
    rows += `<tr class="${cls}">
      <td class="row-label">${v.label}</td>
      ${cm(d.obj1_m[0])}${cm(d.obj1_m[1])}${cm(d.obj1_m[2])}
      ${cm(d.obj2_m[0])}${cm(d.obj2_m[1])}${cm(d.obj2_m[2])}
      ${plain(d.distance_cm)}
      ${cm(d.vector_m[0])}${cm(d.vector_m[1])}${cm(d.vector_m[2])}
      ${confTd}
    </tr>`;
  });
  document.getElementById('variants-tbody').innerHTML = rows;
}
</script>
</body>
</html>
"""


# ── routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return HTML_PAGE


@app.route("/health")
def health():
    return jsonify({"status": "ok", "mlp_available": mlp_available})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        f    = request.files["image"]
        obj1 = request.form.get("object_1", "object 1").strip()
        obj2 = request.form.get("object_2", "object 2").strip()

        def _f(key, default): return float(request.form.get(key, "").strip() or default)
        def _i(key, default): return int(  request.form.get(key, "").strip() or default)

        use_mlp      = request.form.get("use_mlp",       "true").lower()  == "true"
        use_z_anchor = request.form.get("use_z_anchor",  "false").lower() == "true"
        run_base     = request.form.get("run_base",       "false").lower() == "true"
        do_sample    = request.form.get("do_sample",      "false").lower() == "true"
        max_new_tok  = _i("max_new_tokens", 512)
        temperature  = _f("temperature",    1.0)
        conf_scale   = _f("conf_scale",     0.05)
        ref_depth_raw = request.form.get("ref_depth_cm", "").strip()
        ref_depth_cm  = float(ref_depth_raw) if ref_depth_raw else None

        anchor_fx_raw = request.form.get("anchor_fx", "").strip()
        anchor_fy_raw = request.form.get("anchor_fy", "").strip()
        anchor_frac = None
        if anchor_fx_raw and anchor_fy_raw:
            try:
                anchor_frac = (float(anchor_fx_raw), float(anchor_fy_raw))
            except ValueError:
                pass

        pil_img = Image.open(f.stream).convert("RGB")

        # ── v6 prediction ─────────────────────────────────────────────────────
        pred, hidden_tensor, raw_response, err = run_model(
            pil_img, obj1, obj2,
            max_new_tokens=max_new_tok, do_sample=do_sample,
            temperature=temperature, ref_depth_cm=ref_depth_cm,
        )
        if err:
            return jsonify({"error": err, "raw_response": raw_response}), 200

        p1 = parse3(pred.get("object_1_translation_m"))
        p2 = parse3(pred.get("object_2_translation_m"))
        pv = parse3(pred.get("vector_object_1_to_2_m"))
        if not p1 or not p2 or not pv:
            return jsonify({"error": "Could not parse 3D values",
                            "raw_response": raw_response[:500]}), 200

        dist_raw  = l2(p1, p2)
        model_raw = {
            "obj1_m":     [round(x, 4) for x in p1],
            "obj2_m":     [round(x, 4) for x in p2],
            "vector_m":   [round(x, 4) for x in pv],
            "distance_m":  round(dist_raw, 4),
            "distance_cm": round(dist_raw * 100, 2),
        }

        model_corrected = None
        if use_mlp and mlp_model is not None:
            corrected, conf = apply_mlp(hidden_tensor, conf_scale=conf_scale)
            if corrected is not None:
                cp1 = corrected[0:3]; cp2 = corrected[3:6]; cv_ = corrected[6:9]
                cdist = l2(cp1, cp2)
                model_corrected = {
                    "obj1_m":     [round(x, 4) for x in cp1],
                    "obj2_m":     [round(x, 4) for x in cp2],
                    "vector_m":   [round(x, 4) for x in cv_],
                    "distance_m":  round(cdist, 4),
                    "distance_cm": round(cdist * 100, 2),
                    "confidence":  round(conf * 100, 1) if conf is not None else None,
                }

        model_anchored = None
        anchor_source  = None
        if use_z_anchor and ref_depth_cm and ref_depth_cm > 0:
            anchor_source = f"user ({ref_depth_cm:.0f} cm)"
            base = model_corrected if model_corrected else model_raw
            anchored = z_anchor(base, ref_depth_cm / 100.0)
            if model_corrected and model_corrected.get("confidence") is not None:
                anchored["confidence"] = model_corrected["confidence"]
            anchored["anchor_source"] = anchor_source
            model_anchored = anchored

        base_model_result = None
        base_raw_response = None
        if run_base:
            print("Running base model…")
            bp, base_raw_response, berr = run_base_model(
                pil_img, obj1, obj2,
                max_new_tokens=max_new_tok, do_sample=do_sample,
                temperature=temperature, ref_depth_cm=ref_depth_cm,
            )
            if bp:
                bp1 = parse3(bp.get("object_1_translation_m"))
                bp2 = parse3(bp.get("object_2_translation_m"))
                bpv = parse3(bp.get("vector_object_1_to_2_m"))
                if bp1 and bp2 and bpv:
                    bdist = l2(bp1, bp2)
                    base_model_result = {
                        "obj1_m":     [round(x, 4) for x in bp1],
                        "obj2_m":     [round(x, 4) for x in bp2],
                        "vector_m":   [round(x, 4) for x in bpv],
                        "distance_m":  round(bdist, 4),
                        "distance_cm": round(bdist * 100, 2),
                    }
                    if use_z_anchor and ref_depth_cm and ref_depth_cm > 0:
                        base_model_result = z_anchor(base_model_result, ref_depth_cm / 100.0)
                        base_model_result["anchor_source"] = anchor_source

        base_label = ("Base + z-anchor" if (base_model_result and base_model_result.get("anchor_source"))
                      else "Base (no FT)")
        all_variants = {
            "base":      {"data": base_model_result, "label": base_label},
            "raw":       {"data": model_raw,         "label": "v6 raw"},
            "corrected": {"data": model_corrected,   "label": "v6 + MLP"},
            "anchored":  {"data": model_anchored,    "label": f"v6 + z-anchor ({anchor_source or '—'})"},
        }

        annotated_b64 = draw_vector_overlay(pil_img, all_variants, anchor_frac)

        return jsonify({
            "success":         True,
            "object_1":        obj1,
            "object_2":        obj2,
            "model_raw":       model_raw,
            "model_corrected": model_corrected,
            "model_anchored":  model_anchored,
            "base_model":      base_model_result,
            "all_variants":    all_variants,
            "annotated_b64":   annotated_b64,
            "raw_response":    raw_response[-800:],
            "base_raw_response": base_raw_response[-400:] if base_raw_response else None,
        }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5008)
    args = p.parse_args()
    print(f"Starting v6 demo portal on http://0.0.0.0:{args.port}")
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=False)
