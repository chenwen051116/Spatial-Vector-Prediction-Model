#!/usr/bin/env python3
"""Minimal AprilTag position finder — upload an image, get tag positions back."""
from flask import Flask, request, render_template_string
import cv2
import numpy as np
from PIL import Image
import io, base64, math

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

_PARAMS = cv2.aruco.DetectorParameters()
_PARAMS.adaptiveThreshWinSizeMin    = 3
_PARAMS.adaptiveThreshWinSizeMax    = 299
_PARAMS.adaptiveThreshWinSizeStep   = 2
_PARAMS.adaptiveThreshConstant      = 0
_PARAMS.polygonalApproxAccuracyRate = 0.25
_PARAMS.minCornerDistanceRate       = 0.001
_PARAMS.minMarkerDistanceRate       = 0.001
_PARAMS.minMarkerPerimeterRate      = 0.001
_PARAMS.maxMarkerPerimeterRate      = 10.0
_PARAMS.errorCorrectionRate         = 1.0
_PARAMS.minOtsuStdDev               = 0.0

_FAMILIES = [
    ("APRILTAG_36h11", cv2.aruco.DICT_APRILTAG_36H11),
    ("APRILTAG_36h10", cv2.aruco.DICT_APRILTAG_36H10),
    ("APRILTAG_25h9",  cv2.aruco.DICT_APRILTAG_25H9),
    ("APRILTAG_16h5",  cv2.aruco.DICT_APRILTAG_16H5),
    ("ARUCO_MIP_36h12",cv2.aruco.DICT_ARUCO_MIP_36H12),
    ("ARUCO_4x4_250",  cv2.aruco.DICT_4X4_250),
    ("ARUCO_5x5_250",  cv2.aruco.DICT_5X5_250),
    ("ARUCO_6x6_250",  cv2.aruco.DICT_6X6_250),
    ("ARUCO_7x7_250",  cv2.aruco.DICT_7X7_250),
]


def detect_all(gray):
    """Try every family, return list of {family, id, cx, cy, corners}."""
    results = []
    imgs_to_try = [gray]

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    imgs_to_try.append(clahe.apply(gray))

    bright = np.clip(gray.astype(np.float32) * 1.8, 0, 255).astype(np.uint8)
    imgs_to_try.append(bright)

    h, w = gray.shape
    up = cv2.resize(gray, (int(w * 2), int(h * 2)), interpolation=cv2.INTER_LINEAR)
    imgs_to_try.append(up)

    seen = set()  # (family, id) already found

    for name, dict_id in _FAMILIES:
        d   = cv2.aruco.getPredefinedDictionary(dict_id)
        det = cv2.aruco.ArucoDetector(d, _PARAMS)
        for scale_i, img in enumerate(imgs_to_try):
            scale = 0.5 if scale_i == 3 else 1.0  # undo 2x upscale
            cl, ids, _ = det.detectMarkers(img)
            if ids is None:
                continue
            for corners, tid in zip(cl, ids.flatten()):
                tid = int(tid)
                key = (name, tid)
                if key in seen:
                    continue
                seen.add(key)
                pts = corners[0] * scale
                cx  = float(pts[:, 0].mean())
                cy  = float(pts[:, 1].mean())
                results.append({
                    "family":  name,
                    "id":      tid,
                    "cx_px":   round(cx, 1),
                    "cy_px":   round(cy, 1),
                    "corners": pts.tolist(),
                })

    return results


def annotate(np_img, tags):
    out = np_img.copy()
    for t in tags:
        pts = np.array(t["corners"], dtype=np.float32)
        cv2.polylines(out, [pts.astype(np.int32)], True, (0, 220, 60), 3)
        cx, cy = int(t["cx_px"]), int(t["cy_px"])
        label  = f"{t['family']}  ID={t['id']}  ({cx},{cy})"
        cv2.putText(out, label, (cx - 60, cy - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 60), 2)
    return out


PAGE = """<!DOCTYPE html>
<html><head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AprilTag Finder</title>
<style>
body{font-family:sans-serif;background:#0f172a;color:#e2e8f0;padding:20px;max-width:700px;margin:auto}
h2{margin-bottom:16px}
input[type=file]{display:block;width:100%;padding:10px;background:#1e293b;border:1px solid #334155;
  border-radius:8px;color:#e2e8f0;margin-bottom:12px;box-sizing:border-box}
button{width:100%;padding:14px;background:#2563eb;color:#fff;border:none;border-radius:8px;
  font-size:1rem;font-weight:700;cursor:pointer}
button:hover{background:#1d4ed8}
.card{background:#1e293b;border-radius:10px;padding:16px;margin-top:20px}
.found{color:#4ade80;font-weight:700;font-size:1.1rem;margin-bottom:8px}
.none{color:#f87171;font-weight:700}
table{width:100%;border-collapse:collapse;margin-top:8px;font-size:.9rem}
th{background:#0f172a;padding:7px;text-align:left;color:#94a3b8}
td{padding:7px;border-top:1px solid #334155}
img{max-width:100%;border-radius:8px;margin-top:12px}
</style></head>
<body>
<h2>AprilTag Finder</h2>
<form method="POST" action="/detect" enctype="multipart/form-data">
  <input type="file" name="image" accept="image/*" required>
  <button type="submit">Detect Tags</button>
</form>
{% if tags is defined %}
<div class="card">
  {% if tags %}
    <div class="found">Found {{ tags|length }} tag(s)</div>
    <table>
      <tr><th>Family</th><th>ID</th><th>Center (px)</th></tr>
      {% for t in tags %}
      <tr>
        <td>{{ t.family }}</td>
        <td>{{ t.id }}</td>
        <td>{{ t.cx_px }}, {{ t.cy_px }}</td>
      </tr>
      {% endfor %}
    </table>
  {% else %}
    <div class="none">No tags detected in any family.<br>
    Try better lighting, flatter angle, or a larger/closer tag.</div>
  {% endif %}
  {% if img_b64 %}
  <img src="data:image/png;base64,{{ img_b64 }}">
  {% endif %}
</div>
{% endif %}
</body></html>"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/detect", methods=["POST"])
def detect():
    f = request.files.get("image")
    if not f:
        return "No image", 400

    pil_img = Image.open(f.stream).convert("RGB")
    pil_img.save("/tmp/last_at_finder.jpg", quality=95)

    np_img = np.array(pil_img)
    gray   = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)

    tags = detect_all(gray)

    ann    = annotate(np_img, tags)
    buf    = io.BytesIO()
    Image.fromarray(ann).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    return render_template_string(PAGE, tags=tags, img_b64=img_b64)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5010)
    a = p.parse_args()
    print(f"Open: http://localhost:{a.port}")
    app.run(host="0.0.0.0", port=a.port, debug=False)
