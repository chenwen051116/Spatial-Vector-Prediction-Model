#!/usr/bin/env python3
"""
Mobile-friendly demo: upload a photo, model predicts spatial vector,
compare with AprilTag ground truth and your own guess.

Usage:
    venv_qwen3/bin/python3 web_demo.py [--port 5050]
    Then open  http://<your-ip>:5050  on your phone (same WiFi).
"""

import os, sys, json, math, base64, argparse, traceback
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"]   = "eager"

from pathlib import Path
from io import BytesIO

import numpy as np
import cv2
import torch
from PIL import Image, ExifTags
from flask import Flask, request, jsonify, render_template_string, redirect, url_for

PROJECT    = Path(__file__).parent
V6_ADAPTER = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# ── load model ────────────────────────────────────────────────────────────────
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
print(f"Model ready on {device}")

# ── AprilTag detector ─────────────────────────────────────────────────────────
_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
_PARAMS = cv2.aruco.DetectorParameters()
_PARAMS.adaptiveThreshWinSizeMin    = 3
_PARAMS.adaptiveThreshWinSizeMax    = 99
_PARAMS.adaptiveThreshWinSizeStep   = 2
_PARAMS.adaptiveThreshConstant      = 1
_PARAMS.polygonalApproxAccuracyRate = 0.15
_PARAMS.minCornerDistanceRate       = 0.005
_PARAMS.minMarkerDistanceRate       = 0.005
_PARAMS.minMarkerPerimeterRate      = 0.005
_PARAMS.maxMarkerPerimeterRate      = 10.0
_PARAMS.errorCorrectionRate         = 1.0
_PARAMS.minOtsuStdDev               = 0.5
_PARAMS.cornerRefinementMethod      = cv2.aruco.CORNER_REFINE_SUBPIX
_PARAMS.cornerRefinementWinSize     = 5
_PARAMS.cornerRefinementMaxIterations = 50
_PARAMS.cornerRefinementMinAccuracy  = 0.05
_DET = cv2.aruco.ArucoDetector(_DICT, _PARAMS)


def _obj_pts(side_m):
    h = side_m / 2
    return np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]], dtype=np.float64)


def get_K(img: Image.Image):
    W, H = img.size
    fl35 = 26.0  # iPhone 13 mini default
    try:
        exif_raw = img._getexif()
        if exif_raw:
            exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
            v = exif.get("FocalLengthIn35mmFilm")
            if v and v > 0:
                fl35 = float(v)
    except Exception:
        pass
    sensor = 36.0 if W >= H else 24.0
    dim    = W    if W >= H else H
    f_px   = fl35 * dim / sensor
    return np.array([[f_px,0,W/2],[0,f_px,H/2],[0,0,1]], dtype=np.float64), f_px


def detect_tags(img: Image.Image, tag_side_m: float, id1: int, id2: int):
    np_img = np.array(img)
    gray   = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    corners_list, ids, _ = _DET.detectMarkers(gray)

    K, f_px = get_K(img)
    dist    = np.zeros((4,1), dtype=np.float64)
    obj_pts = _obj_pts(tag_side_m)
    poses   = {}
    draw    = np_img.copy()

    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(draw, corners_list, ids)
        seen = set()
        for i, tid in enumerate(ids.flatten()):
            tid = int(tid)
            if tid in seen: continue
            seen.add(tid)
            img_pts = corners_list[i][0].astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                           flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok: continue
            tv = tvec.flatten().tolist()
            poses[tid] = {"tvec": [round(v,4) for v in tv]}
            cv2.drawFrameAxes(draw, K, dist, rvec, tvec, tag_side_m * 1.5)
            cx = int(corners_list[i][0,:,0].mean())
            cy = int(corners_list[i][0,:,1].mean())
            col = (0,220,80) if tid==id1 else (80,160,255) if tid==id2 else (200,200,200)
            cv2.putText(draw, f"ID{tid} z={tv[2]*100:.1f}cm",
                        (cx-45, cy-12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

    # draw vector arrow between detected tags
    if id1 in poses and id2 in poses:
        def proj(tv):
            x = int(K[0,0]*tv[0]/tv[2]+K[0,2])
            y = int(K[1,1]*tv[1]/tv[2]+K[1,2])
            return (x,y)
        p0 = proj(poses[id1]["tvec"]); p1 = proj(poses[id2]["tvec"])
        cv2.arrowedLine(draw, p0, p1, (255,140,0), 3, tipLength=0.04)

    buf = BytesIO(); Image.fromarray(draw).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()

    gt = None
    if id1 in poses and id2 in poses:
        t0 = poses[id1]["tvec"]; t1 = poses[id2]["tvec"]
        vec  = [t1[i]-t0[i] for i in range(3)]
        dist_gt = math.sqrt(sum(v**2 for v in vec))
        gt = {
            "obj1_m":     t0,
            "obj2_m":     t1,
            "vector_m":   [round(v,4) for v in vec],
            "distance_m":  round(dist_gt,4),
            "distance_cm": round(dist_gt*100,2),
        }

    found_ids = list(poses.keys())
    return gt, found_ids, b64


# ── model inference ───────────────────────────────────────────────────────────
def extract_json(text: str):
    import re
    fenced = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if fenced: text = fenced.group(1)
    j0 = text.find("{"); j1 = text.rfind("}") + 1
    if j0 < 0 or j1 <= j0: return None
    try: return json.loads(text[j0:j1])
    except Exception: pass
    for s in range(len(text)):
        if text[s] != '{': continue
        for e in range(len(text), s, -1):
            if text[e-1] != '}': continue
            try: return json.loads(text[s:e])
            except: continue
    return None


def run_model(img: Image.Image, obj1: str, obj2: str):
    question = (
        f'In the image, where is the "{obj1}" and where is the "{obj2}" '
        f"in camera space (metres)? "
        f"Return JSON with keys: object_1_name, object_2_name, "
        f"object_1_translation_m [x,y,z], object_2_translation_m [x,y,z], "
        f"vector_object_1_to_2_m [x,y,z], distance_m."
    )
    messages = [{"role": "user", "content": [
        {"type": "text",  "text": question},
        {"type": "image", "image": img},
    ]}]
    text   = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)
    inputs = tokenizer(text=text, images=[img], return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=300, do_sample=False, use_cache=True)
    response = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
    print(f"[model] {repr(response[:400])}")
    pred = extract_json(response)
    if pred is None:
        return None, response
    def p3(k):
        v = pred.get(k)
        return [float(x) for x in v] if isinstance(v, list) and len(v)==3 else None
    obj1_m = p3("object_1_translation_m")
    obj2_m = p3("object_2_translation_m")
    vec    = p3("vector_object_1_to_2_m")
    dist   = pred.get("distance_m")
    if obj1_m and obj2_m and vec is None:
        vec = [obj2_m[i]-obj1_m[i] for i in range(3)]
    if vec and dist is None:
        dist = math.sqrt(sum(v**2 for v in vec))
    if not (obj1_m and obj2_m and vec): return None, response
    dist = float(dist)
    return {
        "obj1_m":     [round(x,4) for x in obj1_m],
        "obj2_m":     [round(x,4) for x in obj2_m],
        "vector_m":   [round(x,4) for x in vec],
        "distance_m":  round(dist,4),
        "distance_cm": round(dist*100,2),
    }, response


# ── routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(PAGE_UPLOAD)

@app.route("/health")
def health():
    return "ok"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files or request.files["image"].filename == "":
            return render_template_string(PAGE_UPLOAD, error="Please choose a photo first.")

        f           = request.files["image"]
        obj1        = request.form.get("obj1", "red coke can").strip()
        obj2        = request.form.get("obj2", "orange coke can").strip()
        tag_side_cm = float(request.form.get("tag_side_cm", "3.0") or "3.0")
        id1         = int(request.form.get("id1", "0") or "0")
        id2         = int(request.form.get("id2", "1") or "1")

        def _f(k):
            v = request.form.get(k, "").strip()
            return float(v) if v else None
        gx, gy, gz = _f("guess_x"), _f("guess_y"), _f("guess_z")
        guess = None
        if gx is not None and gy is not None and gz is not None:
            dist_g = math.sqrt(gx**2 + gy**2 + gz**2)
            guess = {"vector_m": [gx, gy, gz],
                     "distance_m": round(dist_g, 4),
                     "distance_cm": round(dist_g * 100, 2)}

        img = Image.open(f.stream).convert("RGB")
        W, H = img.size
        if max(W, H) > 1120:
            s = 1120 / max(W, H)
            img = img.resize((int(W*s), int(H*s)), Image.LANCZOS)

        gt, found_ids, annotated_b64 = detect_tags(img, tag_side_cm / 100.0, id1, id2)
        model_result, raw_response   = run_model(img, obj1, obj2)

        return render_template_string(PAGE_RESULT,
            obj1=obj1, obj2=obj2,
            model=model_result, gt=gt,
            found_ids=found_ids, guess=guess,
            annotated_b64=annotated_b64,
            raw_response=raw_response[:800],
            id1=id1, id2=id2,
        )
    except Exception:
        err = traceback.format_exc()
        return render_template_string(PAGE_UPLOAD, error=err), 500


# ── shared CSS ────────────────────────────────────────────────────────────────
_CSS = """
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
     background:#0f172a;color:#e2e8f0;min-height:100vh;padding:16px}
h1{font-size:1.2rem;font-weight:700;color:#f8fafc;margin-bottom:4px}
.sub{font-size:.8rem;color:#64748b;margin-bottom:18px}
.card{background:#1e293b;border-radius:12px;padding:16px;margin-bottom:14px;border:1px solid #334155}
.ct{font-size:.72rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:#64748b;margin-bottom:10px}
label{font-size:.82rem;color:#94a3b8;display:block;margin-bottom:4px}
input[type=text],input[type=number],input[type=file]{
  width:100%;padding:10px 12px;background:#0f172a;border:1px solid #334155;
  border-radius:8px;color:#f1f5f9;font-size:.95rem;margin-bottom:10px}
input[type=file]{padding:8px;color:#94a3b8;cursor:pointer}
input:focus{outline:none;border-color:#3b82f6}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}
.btn{display:block;width:100%;padding:14px;border:none;border-radius:10px;
     font-size:1rem;font-weight:700;cursor:pointer;margin-bottom:12px;text-align:center;text-decoration:none}
.btn-blue{background:#1d4ed8;color:#fff}
.btn-green{background:#16a34a;color:#fff}
.btn-slate{background:#334155;color:#cbd5e1}
.btn:active{opacity:.85}
.rgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}
.rcol{background:#0f172a;border-radius:10px;padding:10px 8px;border:1px solid #334155}
.rcol-title{font-size:.68rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;margin-bottom:8px;text-align:center}
.rc-guess{border-color:#7c3aed}.rc-guess .rcol-title{color:#a78bfa}
.rc-model{border-color:#2563eb}.rc-model .rcol-title{color:#60a5fa}
.rc-tag  {border-color:#16a34a}.rc-tag   .rcol-title{color:#4ade80}
.rc-na{opacity:.4}
.mrow{margin-bottom:7px}
.mlabel{font-size:.68rem;color:#64748b}
.mval{font-size:1rem;font-weight:700}
.badge{display:inline-block;font-size:.65rem;font-weight:600;padding:1px 5px;
       border-radius:4px;background:#7f1d1d;color:#fca5a5;margin-left:4px}
.badge.ok{background:#14532d;color:#86efac}
.ts{font-size:.8rem;padding:8px 12px;border-radius:8px;margin-bottom:10px}
.ts-ok  {background:#14532d;color:#86efac}
.ts-miss{background:#451a03;color:#fdba74}
.ts-none{background:#1e1b4b;color:#a5b4fc}
.aimg{width:100%;border-radius:10px;margin-top:4px}
summary{cursor:pointer;font-size:.82rem;color:#64748b}
details[open] summary{color:#94a3b8;margin-bottom:8px}
.err{background:#7f1d1d;color:#fca5a5;padding:12px;border-radius:8px;
     margin-bottom:14px;font-size:.82rem;white-space:pre-wrap}
</style>
"""

# ── upload page ───────────────────────────────────────────────────────────────
PAGE_UPLOAD = """<!DOCTYPE html><html><head><title>Spatial Vector Demo</title>""" + _CSS + """
</head><body>
<h1>Spatial Vector Demo</h1>
<p class="sub">Upload a photo — model predicts the 3D vector between two objects.</p>

{% if error %}<div class="err">{{ error }}</div>{% endif %}

<form method="POST" action="/predict" enctype="multipart/form-data">

  <div class="card">
    <div class="ct">Photo</div>
    <input type="file" name="image" accept="image/*" required>
  </div>

  <div class="card">
    <div class="ct">Objects</div>
    <div class="row2">
      <div><label>Object 1</label><input type="text" name="obj1" value="red coke can"></div>
      <div><label>Object 2</label><input type="text" name="obj2" value="orange coke can"></div>
    </div>
  </div>

  <div class="card">
    <div class="ct">Your Guess — vector from obj1 to obj2 in metres (optional)</div>
    <div class="row3">
      <div><label>X (right+)</label><input type="number" name="guess_x" step="0.01" placeholder="0.20"></div>
      <div><label>Y (down+)</label><input type="number" name="guess_y" step="0.01" placeholder="0.00"></div>
      <div><label>Z (fwd+)</label> <input type="number" name="guess_z" step="0.01" placeholder="0.05"></div>
    </div>
  </div>

  <details style="margin-bottom:14px">
    <summary>AprilTag settings</summary>
    <div class="card" style="margin-top:8px;margin-bottom:0">
      <div class="row3">
        <div><label>Tag side (cm)</label><input type="number" name="tag_side_cm" value="3.0" step="0.1"></div>
        <div><label>ID for obj 1</label> <input type="number" name="id1" value="0" step="1"></div>
        <div><label>ID for obj 2</label> <input type="number" name="id2" value="1" step="1"></div>
      </div>
    </div>
  </details>

  <button type="submit" class="btn btn-green">Run Model</button>
</form>
</body></html>
"""

# ── result page ───────────────────────────────────────────────────────────────
PAGE_RESULT = """<!DOCTYPE html><html><head><title>Results</title>""" + _CSS + """
</head><body>
<h1>Results</h1>
<p class="sub">{{ obj1 }} → {{ obj2 }}</p>

{# tag status #}
{% if gt and gt.vector_m %}
  <div class="ts ts-ok">AprilTags detected (IDs {{ found_ids|join(', ') }}) — ground truth available</div>
{% elif found_ids %}
  <div class="ts ts-miss">Tags found [{{ found_ids|join(', ') }}] but need both ID {{ id1 }} and {{ id2 }}</div>
{% else %}
  <div class="ts ts-none">No AprilTags detected — model only, no ground truth</div>
{% endif %}

{# result grid #}
<div class="rgrid">

  {# guess #}
  {% if guess %}
  <div class="rcol rc-guess">
    <div class="rcol-title">Your Guess</div>
    {% for label, i in [('X right',0),('Y down',1),('Z fwd',2)] %}
    <div class="mrow"><div class="mlabel">{{ label }}</div>
      <div class="mval">{{ "%.2f"|format(guess.vector_m[i]*100) }}cm</div></div>
    {% endfor %}
    <div class="mrow" style="border-top:1px solid #334155;padding-top:6px;margin-top:4px">
      <div class="mlabel">Distance</div>
      <div class="mval">{{ "%.2f"|format(guess.distance_cm) }}cm
        {% if gt and gt.vector_m %}
          {% set err = ((guess.vector_m[0]-gt.vector_m[0])**2+(guess.vector_m[1]-gt.vector_m[1])**2+(guess.vector_m[2]-gt.vector_m[2])**2)**0.5*100 %}
          <span class="badge {% if err<5 %}ok{% endif %}">err {{ "%.2f"|format(err) }}cm</span>
        {% endif %}
      </div>
    </div>
  </div>
  {% else %}
  <div class="rcol rc-guess rc-na">
    <div class="rcol-title">Your Guess</div>
    <div style="font-size:.78rem;color:#475569;text-align:center;padding-top:12px">not entered</div>
  </div>
  {% endif %}

  {# model #}
  {% if model %}
  <div class="rcol rc-model">
    <div class="rcol-title">Model</div>
    {% for label, i in [('X right',0),('Y down',1),('Z fwd',2)] %}
    <div class="mrow"><div class="mlabel">{{ label }}</div>
      <div class="mval">{{ "%.2f"|format(model.vector_m[i]*100) }}cm</div></div>
    {% endfor %}
    <div class="mrow" style="border-top:1px solid #334155;padding-top:6px;margin-top:4px">
      <div class="mlabel">Distance</div>
      <div class="mval">{{ "%.2f"|format(model.distance_cm) }}cm
        {% if gt and gt.vector_m %}
          {% set err = ((model.vector_m[0]-gt.vector_m[0])**2+(model.vector_m[1]-gt.vector_m[1])**2+(model.vector_m[2]-gt.vector_m[2])**2)**0.5*100 %}
          <span class="badge {% if err<5 %}ok{% endif %}">err {{ "%.2f"|format(err) }}cm</span>
        {% endif %}
      </div>
    </div>
  </div>
  {% else %}
  <div class="rcol rc-model rc-na">
    <div class="rcol-title">Model</div>
    <div style="font-size:.78rem;color:#475569;text-align:center;padding-top:12px">parse failed</div>
  </div>
  {% endif %}

  {# apriltag gt #}
  {% if gt and gt.vector_m %}
  <div class="rcol rc-tag">
    <div class="rcol-title">AprilTag GT</div>
    {% for label, i in [('X right',0),('Y down',1),('Z fwd',2)] %}
    <div class="mrow"><div class="mlabel">{{ label }}</div>
      <div class="mval">{{ "%.2f"|format(gt.vector_m[i]*100) }}cm</div></div>
    {% endfor %}
    <div class="mrow" style="border-top:1px solid #334155;padding-top:6px;margin-top:4px">
      <div class="mlabel">Distance</div>
      <div class="mval">{{ "%.2f"|format(gt.distance_cm) }}cm</div>
    </div>
  </div>
  {% else %}
  <div class="rcol rc-tag rc-na">
    <div class="rcol-title">AprilTag GT</div>
    <div style="font-size:.78rem;color:#475569;text-align:center;padding-top:12px">not available</div>
  </div>
  {% endif %}

</div>

{# annotated image #}
<div class="card">
  <div class="ct">Annotated Image</div>
  <img class="aimg" src="data:image/jpeg;base64,{{ annotated_b64 }}" alt="annotated">
</div>

{# raw output #}
<details>
  <summary>Raw model output</summary>
  <div class="card" style="margin-top:8px">
    <pre style="font-size:.72rem;color:#94a3b8;white-space:pre-wrap;word-break:break-all">{{ raw_response }}</pre>
  </div>
</details>

<a href="/" class="btn btn-slate" style="margin-top:14px">Try another photo</a>
</body></html>
"""

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()
    print(f"\nOpen on your phone: http://<your-ip>:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=False)
