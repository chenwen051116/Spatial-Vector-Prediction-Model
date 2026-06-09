#!/usr/bin/env python3
"""Web portal for v6 Spatial Vector Prediction Model."""

import os
import re
import sys
import json
import math
import base64
import traceback
from io import BytesIO
from pathlib import Path

os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

import torch
from PIL import Image
from flask import Flask, request, jsonify

# ── paths ──────────────────────────────────────────────────────────────────
PROJECT = Path(__file__).parent
V6_ADAPTER = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"
MLP_CKPT   = PROJECT / "correction_mlp/checkpoints_v6/best.pt"
MLP_NORM   = PROJECT / "correction_mlp/data/norm_stats.json"
UPLOAD_DIR = PROJECT / "uploads_v6"
UPLOAD_DIR.mkdir(exist_ok=True)

# ── flask ───────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# ── model loading ───────────────────────────────────────────────────────────
print("Loading v6 model …")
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

# ── correction MLP (optional) ───────────────────────────────────────────────
mlp_model = None
mlp_norm   = None

sys.path.insert(0, str(PROJECT / "correction_mlp"))

# Helper functions for hidden-state extraction (reused from collect_data.py)
from collect_data import (
    find_number_char_spans,
    char_spans_to_token_indices,
    get_10_values_from_json,
)

if MLP_CKPT.exists():
    try:
        from model import CorrectionMLPWithConfidence, CorrectionMLP
        from value_mlp import ValueCorrectionMLP
        state = torch.load(MLP_CKPT, map_location="cpu")
        sd = state.get("model_state", state)
        if any("confidence" in k for k in sd.keys()):
            # proj.weight shape: (proj_dim, hidden_dim + pos_dim)
            # pos_embed.weight shape: (n_values, pos_dim)
            pos_dim = sd["pos_embed.weight"].shape[1]
            hidden_dim = sd["proj.weight"].shape[1] - pos_dim
            mlp_model = CorrectionMLPWithConfidence(hidden_dim=hidden_dim)
        else:
            mlp_model = ValueCorrectionMLP()
        mlp_model.load_state_dict(sd, strict=False)
        mlp_model.eval()
        if MLP_NORM.exists():
            mlp_norm = json.loads(MLP_NORM.read_text())
        print("Correction MLP loaded.")
    except Exception as e:
        print(f"MLP load skipped: {e}")

# ── helpers ─────────────────────────────────────────────────────────────────
def image_to_b64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def parse3(v):
    if not isinstance(v, list) or len(v) != 3:
        return None
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        return None

def l2(a, b):
    return math.sqrt(sum((a[i]-b[i])**2 for i in range(3)))

def apply_mlp(hidden_tensor):
    """hidden_tensor: (1, 10, hidden_dim) from the LLM's last layer, or None."""
    if mlp_model is None or hidden_tensor is None:
        return None, None
    with torch.no_grad():
        out = mlp_model(hidden_tensor)
    if isinstance(out, tuple):
        corrected_norm = out[0].squeeze(0)   # (10,)
        log_error = out[1].squeeze()         # scalar
        expected_err = torch.exp(log_error).item()
        conf = float(torch.exp(-torch.tensor(expected_err) / 0.05))
    else:
        corrected_norm = out.squeeze(0)
        conf = None
    corrected = corrected_norm.tolist()
    if mlp_norm:
        mu = mlp_norm["mean"]; sd = mlp_norm["std"]
        corrected = [corrected[i] * sd[i] + mu[i] for i in range(10)]
    return corrected, conf

def build_question(obj1: str, obj2: str) -> str:
    return (
        f'In the image, where is the "{obj1}" and where is the "{obj2}" '
        f"in camera space (meters)? "
        f"Return JSON with keys: object_1_name, object_2_name, "
        f"object_1_translation_m [x,y,z], object_2_translation_m [x,y,z], "
        f"vector_object_1_to_2_m [x,y,z], distance_m."
    )

# ── inference ────────────────────────────────────────────────────────────────
def run_inference(img: Image.Image, obj1: str, obj2: str):
    question = build_question(obj1, obj2)
    messages = [{"role": "user", "content": [
        {"type": "text", "text": question},
        {"type": "image", "image": img},
    ]}]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = tokenizer(text=text, images=[img], return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    captured_hs = []
    def _hook(module, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if hs is not None:
            captured_hs.append(hs[:, -1, :].detach().cpu().float())
    handle = model.base_model.model.language_model.layers[-1].register_forward_hook(_hook)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=300, do_sample=False, use_cache=True)
    handle.remove()

    response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    j0 = response.find("{"); j1 = response.rfind("}") + 1
    if j0 < 0 or j1 <= j0:
        return None, response, "No JSON found in model output", None
    try:
        pred = json.loads(response[j0:j1])
    except json.JSONDecodeError as e:
        return None, response[j0:j1], f"JSON parse error: {e}", None

    # Build (1, 10, hidden_dim) hidden state tensor for the correction MLP
    hidden_tensor = None
    if mlp_model is not None and captured_hs:
        try:
            gen_hs_t = torch.cat(captured_hs, dim=0)  # (1+gen_len, hidden_dim)
            response_text = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
            pred_vals_raw = get_10_values_from_json(pred)
            if pred_vals_raw is not None:
                resp_enc = tokenizer(
                    text=response_text,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                    add_special_tokens=False,
                )
                offsets = resp_enc["offset_mapping"][0]
                json_start = response_text.find("{")
                if json_start >= 0:
                    char_spans = find_number_char_spans(response_text, json_start, pred_vals_raw)
                    if char_spans is not None:
                        token_groups = char_spans_to_token_indices(char_spans, offsets, 0)
                        if len(token_groups) == 10 and all(len(g) > 0 for g in token_groups):
                            group_vecs = []
                            for group in token_groups:
                                group_t = torch.tensor(group, dtype=torch.long)
                                group_t = group_t[group_t < gen_hs_t.shape[0]]
                                if len(group_t) > 0:
                                    group_vecs.append(gen_hs_t[group_t].mean(0))
                            if len(group_vecs) == 10:
                                hidden_tensor = torch.stack(group_vecs, dim=0).unsqueeze(0)  # (1, 10, hidden_dim)
        except Exception as e:
            print(f"Warning: MLP hidden state extraction failed: {e}")

    return pred, response, None, hidden_tensor

# ── routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return HTML_PAGE

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400
        f = request.files["image"]
        obj1 = request.form.get("object_1", "").strip()
        obj2 = request.form.get("object_2", "").strip()
        use_mlp = request.form.get("use_mlp", "true").lower() == "true"

        if not obj1 or not obj2:
            return jsonify({"error": "Both object names are required"}), 400

        img = Image.open(f.stream).convert("RGB")
        img_b64 = image_to_b64(img)

        pred, raw_response, err, hidden_tensor = run_inference(img, obj1, obj2)
        if err:
            return jsonify({"error": err, "raw_response": raw_response[:500]}), 500

        p1 = parse3(pred.get("object_1_translation_m"))
        p2 = parse3(pred.get("object_2_translation_m"))
        pv = parse3(pred.get("vector_object_1_to_2_m"))
        if not p1 or not p2 or not pv:
            return jsonify({"error": "Could not parse 3D values from model output", "raw_response": raw_response[:500]}), 500

        raw10 = p1 + p2 + pv + [float(pred.get("distance_m", l2(p1, p2)))]
        dist_raw = l2(p1, p2)

        result = {
            "success": True,
            "image_b64": img_b64,
            "object_1": obj1,
            "object_2": obj2,
            "raw": {
                "obj1_m": [round(x,4) for x in p1],
                "obj2_m": [round(x,4) for x in p2],
                "vector_m": [round(x,4) for x in pv],
                "distance_m": round(dist_raw, 4),
                "distance_cm": round(dist_raw*100, 2),
            },
        }

        if use_mlp and mlp_model is not None:
            corrected, conf = apply_mlp(hidden_tensor)
            if corrected is not None:
                cp1 = corrected[0:3]; cp2 = corrected[3:6]; cv = corrected[6:9]
                cdist = l2(cp1, cp2)
                result["corrected"] = {
                    "obj1_m":   [round(x,4) for x in cp1],
                    "obj2_m":   [round(x,4) for x in cp2],
                    "vector_m": [round(x,4) for x in cv],
                    "distance_m":  round(cdist, 4),
                    "distance_cm": round(cdist*100, 2),
                    "confidence":  round(conf*100, 1) if conf is not None else None,
                }
            else:
                result["corrected"] = None
        else:
            result["corrected"] = None

        return jsonify(result), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok", "mlp": mlp_model is not None})

# ── embedded HTML ─────────────────────────────────────────────────────────────
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Spatial Vector v6</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0f0f1a;
    color: #e2e8f0;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 32px 16px;
  }
  h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
  }
  .subtitle { color: #94a3b8; font-size: 0.9rem; margin-bottom: 32px; }
  .card {
    background: #1e1e2e;
    border: 1px solid #2a2a3e;
    border-radius: 16px;
    padding: 28px;
    width: 100%;
    max-width: 780px;
    margin-bottom: 20px;
  }
  .card h2 { font-size: 1rem; font-weight: 600; color: #a5b4fc; margin-bottom: 18px; letter-spacing: .05em; text-transform: uppercase; }

  /* drop zone */
  .dropzone {
    border: 2px dashed #3a3a5c;
    border-radius: 12px;
    padding: 32px;
    text-align: center;
    cursor: pointer;
    transition: border-color .2s, background .2s;
    position: relative;
  }
  .dropzone:hover, .dropzone.dragover { border-color: #818cf8; background: #1a1a2e; }
  .dropzone input[type=file] { position: absolute; inset: 0; opacity: 0; cursor: pointer; }
  .dropzone .icon { font-size: 2.5rem; margin-bottom: 10px; }
  .dropzone p { color: #64748b; font-size: 0.9rem; }
  .dropzone p span { color: #818cf8; }
  #preview-wrap { margin-top: 16px; display: none; }
  #preview-wrap img { max-width: 100%; max-height: 320px; border-radius: 10px; object-fit: contain; }

  /* inputs */
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  @media(max-width:500px){ .row { grid-template-columns: 1fr; } }
  label { display: block; font-size: 0.8rem; color: #94a3b8; margin-bottom: 6px; }
  input[type=text] {
    width: 100%;
    background: #12121e;
    border: 1px solid #2a2a3e;
    border-radius: 8px;
    padding: 10px 14px;
    color: #e2e8f0;
    font-size: 0.95rem;
    outline: none;
    transition: border-color .2s;
  }
  input[type=text]:focus { border-color: #818cf8; }
  input[type=text]::placeholder { color: #475569; }

  /* toggle */
  .toggle-row { display: flex; align-items: center; gap: 10px; margin-bottom: 20px; }
  .toggle-label { font-size: 0.85rem; color: #94a3b8; }
  .toggle { position: relative; width: 40px; height: 22px; }
  .toggle input { opacity: 0; width: 0; height: 0; }
  .slider {
    position: absolute; inset: 0;
    background: #2a2a3e; border-radius: 11px; cursor: pointer; transition: .2s;
  }
  .slider::before {
    content: ""; position: absolute;
    height: 16px; width: 16px; left: 3px; bottom: 3px;
    background: #94a3b8; border-radius: 50%; transition: .2s;
  }
  .toggle input:checked + .slider { background: #6366f1; }
  .toggle input:checked + .slider::before { transform: translateX(18px); background: #fff; }

  /* button */
  button#run-btn {
    width: 100%;
    padding: 14px;
    background: linear-gradient(135deg, #6366f1, #a855f7);
    color: white;
    border: none;
    border-radius: 10px;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity .2s, transform .1s;
  }
  button#run-btn:hover { opacity: .9; }
  button#run-btn:active { transform: scale(.98); }
  button#run-btn:disabled { opacity: .5; cursor: not-allowed; }

  /* status */
  #status { text-align: center; font-size: 0.85rem; color: #64748b; margin-top: 12px; min-height: 20px; }
  #status.running { color: #818cf8; }
  #status.error { color: #f87171; }

  /* results */
  #results { display: none; }
  .tabs { display: flex; gap: 4px; margin-bottom: 20px; }
  .tab {
    padding: 7px 18px; border-radius: 8px; font-size: 0.85rem; font-weight: 500;
    cursor: pointer; border: 1px solid #2a2a3e; background: transparent; color: #94a3b8;
    transition: all .15s;
  }
  .tab.active { background: #6366f1; border-color: #6366f1; color: white; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  .metric-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px,1fr)); gap: 12px; }
  .metric {
    background: #12121e; border: 1px solid #2a2a3e; border-radius: 10px;
    padding: 14px 16px;
  }
  .metric .key { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: .05em; margin-bottom: 4px; }
  .metric .val { font-size: 1.1rem; font-weight: 600; color: #e2e8f0; }
  .metric .val.highlight { color: #a5b4fc; }
  .metric .val.good { color: #4ade80; }

  .vec-display {
    background: #12121e; border: 1px solid #2a2a3e; border-radius: 10px; padding: 16px;
    font-family: "SF Mono", "Fira Code", monospace; font-size: 0.85rem;
    margin-top: 12px; color: #94a3b8;
  }
  .vec-display span.num { color: #c084fc; }
  .vec-row { margin-bottom: 6px; }
  .vec-key { color: #64748b; min-width: 200px; display: inline-block; }

  .badge-mlp {
    display: inline-block; background: #1a2e1a; border: 1px solid #4ade80;
    color: #4ade80; font-size: 0.7rem; padding: 2px 8px; border-radius: 10px;
    margin-left: 8px; vertical-align: middle;
  }
  .badge-raw {
    display: inline-block; background: #1e1e2e; border: 1px solid #6366f1;
    color: #818cf8; font-size: 0.7rem; padding: 2px 8px; border-radius: 10px;
    margin-left: 8px; vertical-align: middle;
  }

  .conf-bar-wrap { margin-top: 16px; }
  .conf-bar-wrap .clabel { font-size: 0.8rem; color: #94a3b8; margin-bottom: 6px; }
  .conf-bar { height: 8px; background: #2a2a3e; border-radius: 4px; overflow: hidden; }
  .conf-fill { height: 100%; background: linear-gradient(90deg,#6366f1,#a855f7); border-radius: 4px; transition: width .5s; }

  /* visualization */
  .viz-wrap { background: #12121e; border: 1px solid #2a2a3e; border-radius: 10px; padding: 12px; text-align: center; }
  #viz-canvas { max-width: 100%; border-radius: 8px; display: block; margin: 0 auto; }
  .viz-note { color: #475569; font-size: 0.78rem; margin-top: 10px; }
</style>
</head>
<body>
<h1>Spatial Vector v6</h1>
<p class="subtitle">Qwen3-VL-8B · LoRA fine-tuned · real-image spatial prediction</p>

<div class="card" id="input-card">
  <h2>Input</h2>

  <div class="dropzone" id="dropzone">
    <input type="file" id="file-input" accept="image/*">
    <div class="icon">&#128444;</div>
    <p>Drop an image here or <span>browse</span></p>
    <p style="margin-top:4px;font-size:.8rem">JPG, PNG, WebP</p>
  </div>
  <div id="preview-wrap">
    <img id="preview-img" src="" alt="preview">
  </div>

  <div class="row" style="margin-top:20px">
    <div>
      <label for="obj1">Object 1 name</label>
      <input type="text" id="obj1" placeholder="e.g. mug" autocomplete="off">
    </div>
    <div>
      <label for="obj2">Object 2 name</label>
      <input type="text" id="obj2" placeholder="e.g. bowl" autocomplete="off">
    </div>
  </div>

  <div class="toggle-row">
    <label class="toggle">
      <input type="checkbox" id="use-mlp" checked>
      <span class="slider"></span>
    </label>
    <span class="toggle-label">Apply correction MLP</span>
  </div>

  <button id="run-btn" onclick="runInference()">Run</button>
  <div id="status"></div>
</div>

<div class="card" id="results">
  <h2>Results</h2>
  <div class="tabs">
    <button class="tab active" onclick="switchTab('summary')">Summary</button>
    <button class="tab" onclick="switchTab('positions')">Positions</button>
    <button class="tab" onclick="switchTab('visualization')">Visualization</button>
  </div>

  <div id="tab-summary" class="tab-panel active">
    <div class="metric-grid" id="summary-metrics"></div>
    <div id="conf-section" style="display:none">
      <div class="conf-bar-wrap" style="margin-top:16px">
        <div class="clabel">MLP confidence: <span id="conf-val">–</span></div>
        <div class="conf-bar"><div class="conf-fill" id="conf-fill" style="width:0%"></div></div>
      </div>
    </div>
  </div>

  <div id="tab-positions" class="tab-panel">
    <div class="vec-display" id="vec-display"></div>
  </div>

  <div id="tab-visualization" class="tab-panel">
    <div class="viz-wrap">
      <canvas id="viz-canvas"></canvas>
    </div>
    <p class="viz-note">Dot size = depth (larger = nearer, 30–120 cm range). Arrow: <span style="color:#818cf8">obj1</span> → <span style="color:#4ade80">obj2</span>. Projection uses estimated focal length from image size.</p>
  </div>
</div>

<script>
let fileObj = null;

// drag & drop
const dz = document.getElementById("dropzone");
const fi = document.getElementById("file-input");
dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", e => {
  e.preventDefault(); dz.classList.remove("dragover");
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});
fi.addEventListener("change", () => { if (fi.files[0]) setFile(fi.files[0]); });

function setFile(f) {
  fileObj = f;
  const url = URL.createObjectURL(f);
  document.getElementById("preview-img").src = url;
  document.getElementById("preview-wrap").style.display = "block";
}

function setStatus(msg, cls) {
  const el = document.getElementById("status");
  el.textContent = msg;
  el.className = cls || "";
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
  document.getElementById("tab-" + name).classList.add("active");
  event.target.classList.add("active");
}

async function runInference() {
  if (!fileObj) { setStatus("Please upload an image first.", "error"); return; }
  const obj1 = document.getElementById("obj1").value.trim();
  const obj2 = document.getElementById("obj2").value.trim();
  if (!obj1 || !obj2) { setStatus("Please fill in both object names.", "error"); return; }

  const btn = document.getElementById("run-btn");
  btn.disabled = true;
  setStatus("Running inference… (this may take ~30s)", "running");
  document.getElementById("results").style.display = "none";

  const fd = new FormData();
  fd.append("image", fileObj);
  fd.append("object_1", obj1);
  fd.append("object_2", obj2);
  fd.append("use_mlp", document.getElementById("use-mlp").checked ? "true" : "false");

  try {
    const resp = await fetch("/predict", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok || !data.success) {
      setStatus("Error: " + (data.error || "unknown"), "error"); btn.disabled = false; return;
    }
    renderResults(data, obj1, obj2);
    setStatus("Done.", "");
  } catch (e) {
    setStatus("Request failed: " + e, "error");
  }
  btn.disabled = false;
}

// ── visualization helpers ────────────────────────────────────────────────────
function projectPoint(pos_m, imgW, imgH) {
  const [x, y, z] = pos_m;
  if (z <= 0) return null;
  // Estimate focal length from image size (assumes ~53° diagonal FOV)
  const f = Math.max(imgW, imgH);
  return { u: f*(x/z) + imgW/2, v: f*(y/z) + imgH/2, z };
}

function dotRadius(z_m) {
  // Larger dot = nearer; actual dataset range 30 cm–120 cm
  const t = Math.max(0, Math.min(1, (z_m - 0.30) / 0.90));
  return 36 * (1 - t) + 8 * t;
}

function drawArrowViz(ctx, x1, y1, x2, y2, scale) {
  const headLen = 18 * scale;
  const angle = Math.atan2(y2 - y1, x2 - x1);
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.7)";
  ctx.shadowBlur  = 8 * scale;
  ctx.strokeStyle = "rgba(226,232,240,0.92)";
  ctx.fillStyle   = "rgba(226,232,240,0.92)";
  ctx.lineWidth   = 3 * scale;
  ctx.lineCap     = "round";
  // shaft (stop before tip to avoid overlap with arrowhead)
  const shaftEnd = 0.82;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 + (x2-x1)*shaftEnd, y1 + (y2-y1)*shaftEnd);
  ctx.stroke();
  // arrowhead
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - headLen*Math.cos(angle - Math.PI/6), y2 - headLen*Math.sin(angle - Math.PI/6));
  ctx.lineTo(x2 - headLen*Math.cos(angle + Math.PI/6), y2 - headLen*Math.sin(angle + Math.PI/6));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawDotViz(ctx, u, v, z_m, color, label, scale) {
  const r = dotRadius(z_m) * scale;
  // glow
  const grd = ctx.createRadialGradient(u, v, r*0.2, u, v, r*1.5);
  grd.addColorStop(0, color.replace("0.85","0.35"));
  grd.addColorStop(1, color.replace("0.85","0"));
  ctx.save();
  ctx.beginPath(); ctx.arc(u, v, r*1.5, 0, Math.PI*2);
  ctx.fillStyle = grd; ctx.fill();
  ctx.restore();
  // dot
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.8)";
  ctx.shadowBlur  = 6 * scale;
  ctx.beginPath(); ctx.arc(u, v, r, 0, Math.PI*2);
  ctx.fillStyle = color; ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.85)";
  ctx.lineWidth = 2 * scale;
  ctx.stroke();
  ctx.restore();
  // depth label inside dot
  const depthTxt = (z_m*100).toFixed(1) + "cm";
  const fs = Math.max(9, Math.round(r * 0.55)) * scale;
  ctx.save();
  ctx.font = `bold ${fs}px sans-serif`;
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillStyle = "rgba(255,255,255,0.95)";
  ctx.fillText(depthTxt, u, v);
  ctx.restore();
  // name label below
  const nameFontSz = Math.max(11, Math.round(r * 0.65)) * scale;
  ctx.save();
  ctx.font = `bold ${nameFontSz}px sans-serif`;
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  ctx.strokeStyle = "rgba(0,0,0,0.85)"; ctx.lineWidth = 3 * scale;
  ctx.fillStyle = "white";
  const ly = v + r + 4 * scale;
  ctx.strokeText(label, u, ly); ctx.fillText(label, u, ly);
  ctx.restore();
}

function drawVisualization(data, obj1, obj2) {
  const canvas = document.getElementById("viz-canvas");
  const ctx = canvas.getContext("2d");
  const src = data.corrected || data.raw;
  const img = new Image();
  img.onload = function() {
    canvas.width  = img.width;
    canvas.height = img.height;
    ctx.drawImage(img, 0, 0);
    const pt1 = projectPoint(src.obj1_m, img.width, img.height);
    const pt2 = projectPoint(src.obj2_m, img.width, img.height);
    if (!pt1 || !pt2) return;
    // scale dot sizes relative to image (calibrated for 640px wide images)
    const scale = Math.max(img.width, img.height) / 640;
    drawArrowViz(ctx, pt1.u, pt1.v, pt2.u, pt2.v, scale);
    // draw obj2 first so obj1 renders on top
    drawDotViz(ctx, pt2.u, pt2.v, pt2.z, "rgba(74,222,128,0.85)",  obj2, scale);
    drawDotViz(ctx, pt1.u, pt1.v, pt1.z, "rgba(129,140,248,0.85)", obj1, scale);
  };
  img.src = "data:image/png;base64," + data.image_b64;
}

function fmt(v, unit) { return v.toFixed(unit === "cm" ? 2 : 4) + " " + unit; }
function fmtVec(v, scale, unit) {
  const s = scale || 1;
  return `[<span class="num">${(v[0]*s).toFixed(3)}</span>, <span class="num">${(v[1]*s).toFixed(3)}</span>, <span class="num">${(v[2]*s).toFixed(3)}</span>] ${unit}`;
}

function renderResults(data, obj1, obj2) {
  const hasMlp = data.corrected !== null;
  const src = hasMlp ? data.corrected : data.raw;

  // summary metrics
  const grid = document.getElementById("summary-metrics");
  grid.innerHTML = "";
  const metrics = [
    { key: "Distance", val: fmt(src.distance_cm, "cm"), cls: "good" },
    { key: "Vector X", val: fmt(src.vector_m[0]*100, "cm"), cls: "" },
    { key: "Vector Y", val: fmt(src.vector_m[1]*100, "cm"), cls: "" },
    { key: "Vector Z", val: fmt(src.vector_m[2]*100, "cm"), cls: "" },
  ];
  metrics.forEach(m => {
    grid.innerHTML += `<div class="metric"><div class="key">${m.key}</div><div class="val ${m.cls}">${m.val}</div></div>`;
  });

  // title badge
  document.querySelector("#results h2").innerHTML =
    "Results " + (hasMlp ? '<span class="badge-mlp">+ MLP corrected</span>' : '<span class="badge-raw">raw</span>');

  // confidence
  const cs = document.getElementById("conf-section");
  if (hasMlp && data.corrected.confidence !== null) {
    cs.style.display = "block";
    const c = data.corrected.confidence;
    document.getElementById("conf-val").textContent = c.toFixed(1) + "%";
    document.getElementById("conf-fill").style.width = c + "%";
  } else {
    cs.style.display = "none";
  }

  // positions tab
  const vd = document.getElementById("vec-display");
  const r = data.raw; const c = data.corrected;
  let html = "";
  html += `<div class="vec-row"><span class="vec-key">${obj1} position (raw):</span> ${fmtVec(r.obj1_m, 100, "cm")}</div>`;
  html += `<div class="vec-row"><span class="vec-key">${obj2} position (raw):</span> ${fmtVec(r.obj2_m, 100, "cm")}</div>`;
  html += `<div class="vec-row"><span class="vec-key">Vector ${obj1}→${obj2} (raw):</span> ${fmtVec(r.vector_m, 100, "cm")}</div>`;
  if (c) {
    html += `<div class="vec-row" style="margin-top:14px;border-top:1px solid #2a2a3e;padding-top:14px">`;
    html += `<span class="vec-key">${obj1} position (corrected):</span> ${fmtVec(c.obj1_m, 100, "cm")}</div>`;
    html += `<div class="vec-row"><span class="vec-key">${obj2} position (corrected):</span> ${fmtVec(c.obj2_m, 100, "cm")}</div>`;
    html += `<div class="vec-row"><span class="vec-key">Vector ${obj1}→${obj2} (corrected):</span> ${fmtVec(c.vector_m, 100, "cm")}</div>`;
  }
  vd.innerHTML = html;

  drawVisualization(data, obj1, obj2);

  document.getElementById("results").style.display = "block";
  document.getElementById("results").scrollIntoView({ behavior: "smooth" });
}
</script>
</body>
</html>"""

if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5006
    print(f"\n{'='*60}")
    print(f"  Spatial Vector v6 Web Portal")
    print(f"  http://localhost:{port}")
    print(f"  MLP correction: {'enabled' if mlp_model else 'not loaded'}")
    print(f"{'='*60}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
