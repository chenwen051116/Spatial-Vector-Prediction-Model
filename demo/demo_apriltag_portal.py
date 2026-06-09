#!/usr/bin/env python3
"""
AprilTag Demo Portal — compare v6 model predictions against AprilTag ground truth.

Usage:
    venv_qwen3/bin/python3 demo_apriltag_portal.py [--port 5007]
"""

import os, sys, json, math, base64, traceback
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from pathlib import Path
from io import BytesIO

import numpy as np
import cv2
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
mlp_model = None
mlp_norm  = None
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

# ── AprilTag detector (36h11) — maximally lenient ────────────────────────────
_TAG_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
_TAG_PARAMS = cv2.aruco.DetectorParameters()
# Wide threshold sweep — catches tags on dark/textured/low-contrast surfaces
_TAG_PARAMS.adaptiveThreshWinSizeMin    = 3
_TAG_PARAMS.adaptiveThreshWinSizeMax    = 199
_TAG_PARAMS.adaptiveThreshWinSizeStep   = 2
_TAG_PARAMS.adaptiveThreshConstant      = 0
_TAG_PARAMS.polygonalApproxAccuracyRate = 0.25
_TAG_PARAMS.minCornerDistanceRate       = 0.001
_TAG_PARAMS.minMarkerDistanceRate       = 0.001
_TAG_PARAMS.minMarkerPerimeterRate      = 0.001
_TAG_PARAMS.maxMarkerPerimeterRate      = 10.0
_TAG_PARAMS.errorCorrectionRate         = 1.0
_TAG_PARAMS.minOtsuStdDev              = 0.0
# Subpixel corner refinement for better pose accuracy
_TAG_PARAMS.cornerRefinementMethod      = cv2.aruco.CORNER_REFINE_SUBPIX
_TAG_PARAMS.cornerRefinementWinSize     = 5
_TAG_PARAMS.cornerRefinementMaxIterations = 50
_TAG_PARAMS.cornerRefinementMinAccuracy = 0.05
_TAG_DET    = cv2.aruco.ArucoDetector(_TAG_DICT, _TAG_PARAMS)

# Tag corner convention (OpenCV aruco, counter-clockwise from top-left in tag frame)
def _make_obj_pts(side_m: float) -> np.ndarray:
    h = side_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


IPHONE13MINI_FL35 = 26.0  # 26mm equiv, main wide lens

def _fl35_to_fpx(fl35: float, W: int, H: int) -> float:
    sensor_dim = 36.0 if W >= H else 24.0
    img_dim    = W    if W >= H else H
    return float(fl35) * img_dim / sensor_dim


def get_camera_matrix(pil_img: Image.Image, focal_override: float | None = None):
    W, H  = pil_img.size
    # Default: iPhone 13 mini main lens (26mm equiv)
    f_px  = _fl35_to_fpx(IPHONE13MINI_FL35, W, H)
    source = f"iPhone 13 mini default ({IPHONE13MINI_FL35:.0f}mm equiv)"

    if focal_override and focal_override > 0:
        f_px   = focal_override
        source = "user override"
    else:
        try:
            exif_raw = pil_img._getexif()
            if exif_raw:
                exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
                fl35 = exif.get("FocalLengthIn35mmFilm")
                if fl35 and fl35 > 0:
                    f_px   = _fl35_to_fpx(fl35, W, H)
                    source = f"EXIF ({fl35}mm equiv)"
        except Exception:
            pass

    K = np.array([[f_px, 0, W/2], [0, f_px, H/2], [0, 0, 1]], dtype=np.float64)
    return K, f_px, source


_ALL_DICT_NAMES = [
    ("APRILTAG_36h11", cv2.aruco.DICT_APRILTAG_36H11),
    ("APRILTAG_36h10", cv2.aruco.DICT_APRILTAG_36H10),
    ("APRILTAG_25h9",  cv2.aruco.DICT_APRILTAG_25H9),
    ("APRILTAG_16h5",  cv2.aruco.DICT_APRILTAG_16H5),
    ("ARUCO_4x4_50",   cv2.aruco.DICT_4X4_50),
    ("ARUCO_4x4_100",  cv2.aruco.DICT_4X4_100),
    ("ARUCO_5x5_50",   cv2.aruco.DICT_5X5_50),
    ("ARUCO_6x6_50",   cv2.aruco.DICT_6X6_50),
]


def _try_all_families(gray):
    """Try every common dictionary, return (family_name, corners, ids) for first hit."""
    for name, dict_id in _ALL_DICT_NAMES:
        d = cv2.aruco.getPredefinedDictionary(dict_id)
        det = cv2.aruco.ArucoDetector(d, _TAG_PARAMS)
        cl, idarr, _ = det.detectMarkers(gray)
        if idarr is not None and len(idarr) > 0:
            print(f"[AprilTag] found tags with family={name} ids={idarr.flatten().tolist()}", flush=True)
            return name, cl, idarr
    return None, [], None


def _detect_on_gray(gray):
    """Run detector on gray, returning (corners_list, ids) merged from multiple preprocessings."""
    all_corners, all_ids = [], []
    seen = set()

    def _merge(cl, idarr):
        if idarr is None:
            return
        for c, tid in zip(cl, idarr.flatten()):
            tid = int(tid)
            if tid not in seen:
                seen.add(tid)
                all_corners.append(c)
                all_ids.append(tid)

    # 1. raw gray — primary family (36h11)
    cl, idarr, _ = _TAG_DET.detectMarkers(gray)
    _merge(cl, idarr)

    # 2. CLAHE-enhanced
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl2, ids2, _ = _TAG_DET.detectMarkers(clahe.apply(gray))
    _merge(cl2, ids2)

    # 3. gamma boost (brighten dark images)
    bright = np.clip(gray.astype(np.float32) * 1.6, 0, 255).astype(np.uint8)
    _merge(*_TAG_DET.detectMarkers(bright)[:2])

    # 4. 1.5× upscale (helps small/distant tags)
    h, w = gray.shape
    up = cv2.resize(gray, (int(w * 1.5), int(h * 1.5)), interpolation=cv2.INTER_LINEAR)
    cl_up, ids_up, _ = _TAG_DET.detectMarkers(up)
    if ids_up is not None:
        scale = 1.0 / 1.5
        cl_up_scaled = [c * scale for c in cl_up]
        _merge(cl_up_scaled, ids_up)

    if all_ids:
        print(f"[AprilTag] 36h11 found ids={all_ids}", flush=True)
        return all_corners, np.array(all_ids).reshape(-1, 1)

    # 5. Fallback: try all families to diagnose what kind of tag is in the image
    print("[AprilTag] 36h11 not found — trying all families...", flush=True)
    family, cl_f, ids_f = _try_all_families(clahe.apply(gray))
    if family:
        _merge(cl_f, ids_f)
        return all_corners, np.array(all_ids).reshape(-1, 1)

    print("[AprilTag] no tags detected in any family", flush=True)
    return [], None


def detect_apriltags(pil_img: Image.Image, tag_side_m: float,
                     id_obj1: int, id_obj2: int,
                     focal_override: float | None = None):
    np_img = np.array(pil_img)
    gray   = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    corners_list, ids = _detect_on_gray(gray)

    K, f_px, f_source = get_camera_matrix(pil_img, focal_override)
    dist    = np.zeros((4, 1), dtype=np.float64)
    obj_pts = _make_obj_pts(tag_side_m)

    poses   = {}
    draw    = np_img.copy()

    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(draw, corners_list, ids)
        seen_ids = set()
        for i, tid in enumerate(ids.flatten()):
            tid = int(tid)
            # Keep only the first (highest-confidence) detection per ID
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            img_pts = corners_list[i][0].astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                           flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            t = tvec.flatten().tolist()
            poses[tid] = {
                "tvec":       [round(v, 4) for v in t],
                "corners_px": img_pts.tolist(),
            }
            cv2.drawFrameAxes(draw, K, dist, rvec, tvec, tag_side_m * 1.5)
            cx = int(img_pts[:, 0].mean()); cy = int(img_pts[:, 1].mean())
            label = f"ID{tid} z={t[2]*100:.1f}cm"
            color = (0,220,80) if tid == id_obj1 else (80,160,255) if tid == id_obj2 else (200,200,200)
            cv2.putText(draw, label, (cx-45, cy-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if id_obj1 in poses and id_obj2 in poses:
        def proj(t3):
            x = int(K[0,0]*t3[0]/t3[2]+K[0,2]); y = int(K[1,1]*t3[1]/t3[2]+K[1,2])
            return (x, y)
        p0 = proj(poses[id_obj1]["tvec"]); p1 = proj(poses[id_obj2]["tvec"])
        cv2.arrowedLine(draw, p0, p1, (255, 140, 0), 3, tipLength=0.04)

    buf = BytesIO(); Image.fromarray(draw).save(buf, format="PNG")
    annotated_b64 = base64.b64encode(buf.getvalue()).decode()
    return poses, K, f_px, f_source, annotated_b64


# ── model helpers ─────────────────────────────────────────────────────────────
def build_question_base(obj1: str, obj2: str, ref_depth_cm: float | None = None) -> str:
    depth_hint = ""
    if ref_depth_cm and ref_depth_cm > 0:
        depth_hint = (
            f' The objects are approximately {ref_depth_cm:.0f} cm'
            f' ({ref_depth_cm/100:.2f} m) from the camera.'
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


def build_question(obj1: str, obj2: str, ref_depth_cm: float | None = None) -> str:
    depth_hint = ""
    if ref_depth_cm and ref_depth_cm > 0:
        depth_hint = (
            f' Note: the objects are approximately {ref_depth_cm:.0f} cm'
            f' ({ref_depth_cm/100:.2f} m) from the camera.'
        )
    return (
        f'In the image, where is the "{obj1}" and where is the "{obj2}" '
        f"in camera space (meters)?{depth_hint} "
        f"Return JSON with keys: object_1_name, object_2_name, "
        f"object_1_translation_m [x,y,z], object_2_translation_m [x,y,z], "
        f"vector_object_1_to_2_m [x,y,z], distance_m."
    )


def _apply_scale(pred: dict, s: float) -> dict:
    """Apply scale factor s to all xyz predictions and recompute vector/distance."""
    p1 = pred["obj1_m"]; p2 = pred["obj2_m"]
    q1 = [p1[i] * s for i in range(3)]
    q2 = [p2[i] * s for i in range(3)]
    vec  = [q2[i] - q1[i] for i in range(3)]
    dist = math.sqrt(sum(v**2 for v in vec))
    return {
        "obj1_m":      [round(x, 4) for x in q1],
        "obj2_m":      [round(x, 4) for x in q2],
        "vector_m":    [round(x, 4) for x in vec],
        "distance_m":   round(dist, 4),
        "distance_cm":  round(dist * 100, 2),
        "anchor_scale": round(s, 4),
    }


def z_anchor(pred: dict, ref_depth_m: float) -> dict:
    """Rescale so mean(z_obj1, z_obj2) == ref_depth_m."""
    p1 = pred["obj1_m"]; p2 = pred["obj2_m"]
    mean_z = (p1[2] + p2[2]) / 2.0
    if mean_z <= 0:
        return pred
    return _apply_scale(pred, ref_depth_m / mean_z)


def z_anchor_direct(pred: dict, scale: float) -> dict:
    """Multiply all xyz by a user-supplied scale factor directly."""
    if scale <= 0:
        return pred
    return _apply_scale(pred, scale)


def z_offset(pred: dict, offset_m: float) -> dict:
    """Subtract a fixed depth offset from z of both objects, recompute vector/distance."""
    p1 = list(pred["obj1_m"]); p2 = list(pred["obj2_m"])
    p1[2] = p1[2] - offset_m
    p2[2] = p2[2] - offset_m
    vec  = [p2[i] - p1[i] for i in range(3)]
    dist = math.sqrt(sum(v**2 for v in vec))
    return {
        "obj1_m":      [round(x, 4) for x in p1],
        "obj2_m":      [round(x, 4) for x in p2],
        "vector_m":    [round(x, 4) for x in vec],
        "distance_m":   round(dist, 4),
        "distance_cm":  round(dist * 100, 2),
        "z_offset_m":   round(offset_m, 4),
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


def run_model(pil_img: Image.Image, obj1: str, obj2: str,
              max_new_tokens: int = 300, do_sample: bool = False,
              temperature: float = 1.0, ref_depth_cm: float | None = None):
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

    response_full = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
    response_new  = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

    print(f"[v6 prompt_len={prompt_len}] response_new={repr(response_new[:300])}")
    print(f"[v6] response_full[-300:]={repr(response_full[-300:])}")

    search_in = response_new if response_new.strip() else response_full
    pred, json_err = extract_json(search_in)
    if pred is None:
        print(f"[v6 JSON FAIL] err={json_err!r}  search_in={repr(search_in[:300])}")
        return None, None, search_in, json_err

    # Hidden-state extraction for MLP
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


def run_base_model(pil_img: Image.Image, obj1: str, obj2: str,
                   max_new_tokens: int = 300, do_sample: bool = False,
                   temperature: float = 1.0, ref_depth_cm: float | None = None):
    """Run inference with the LoRA adapter disabled (base Qwen3-VL-8B only)."""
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

    response_full = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
    response_new  = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

    search_in = response_new if response_new.strip() else response_full
    print(f"[base_model raw output] {repr(search_in[:500])}")
    pred, json_err = extract_json(search_in)
    if pred is None:
        return None, search_in, json_err
    return pred, response_new, None


def extract_json(text: str):
    """Extract the first valid JSON object from text, handling markdown fences."""
    import re
    # Strip ```json ... ``` or ``` ... ``` fences
    fenced = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    # Find outermost { ... }
    j0 = text.find("{"); j1 = text.rfind("}") + 1
    if j0 < 0 or j1 <= j0:
        return None, "No JSON object found"
    candidate = text[j0:j1]
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError:
        # Scan for any valid JSON object
        for s in range(len(text)):
            if text[s] != '{':
                continue
            for e in range(len(text), s, -1):
                if text[e-1] != '}':
                    continue
                try:
                    return json.loads(text[s:e]), None
                except json.JSONDecodeError:
                    continue
        return None, f"JSON parse failed — raw: {candidate[:200]}"


def parse3(v):
    if not isinstance(v, list) or len(v) != 3:
        return None
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        return None


def l2(a, b):
    return math.sqrt(sum((a[i]-b[i])**2 for i in range(3)))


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
        obj1 = request.form.get("object_1", "coke cola").strip()
        obj2 = request.form.get("object_2", "fanta").strip()

        # ── tunable parameters from UI ────────────────────────────────────────
        use_mlp       = request.form.get("use_mlp",       "true").lower() == "true"
        def _f(key, default): return float(request.form.get(key,"").strip() or default)
        def _i(key, default): return int(  request.form.get(key,"").strip() or default)
        tag_side_cm   = _f("tag_side_cm",   3.0)
        id_obj1       = _i("id_obj1",       0)
        id_obj2       = _i("id_obj2",       1)
        max_new_tok   = _i("max_new_tokens",300)
        do_sample     = request.form.get("do_sample", "false").lower() == "true"
        temperature   = _f("temperature",   1.0)
        conf_scale    = _f("conf_scale",    0.05)
        focal_raw     = request.form.get("focal_px", "").strip()
        focal_override= float(focal_raw) if focal_raw else None
        ref_depth_raw  = request.form.get("ref_depth_cm", "").strip()
        ref_depth_cm   = float(ref_depth_raw) if ref_depth_raw else None
        z_scale_mode   = request.form.get("z_scale_mode", "ref")   # 'ref' | 'direct' | 'offset'
        z_scale_raw    = request.form.get("z_scale_direct", "").strip()
        z_scale_direct = float(z_scale_raw) if z_scale_raw else None
        z_offset_raw   = request.form.get("z_offset_cm", "").strip()
        z_offset_cm_val= float(z_offset_raw) if z_offset_raw else None
        use_z_anchor   = request.form.get("use_z_anchor", "true").lower() == "true"
        run_base       = request.form.get("run_base",     "false").lower() == "true"

        # ── Human guess ───────────────────────────────────────────────────────
        gx_raw = request.form.get("guess_x","").strip()
        gy_raw = request.form.get("guess_y","").strip()
        gz_raw = request.form.get("guess_z","").strip()
        human_guess = None
        if gx_raw and gy_raw and gz_raw:
            gx, gy, gz = float(gx_raw), float(gy_raw), float(gz_raw)
            gdist = math.sqrt(gx**2 + gy**2 + gz**2)
            human_guess = {
                "vector_m":    [round(gx,4), round(gy,4), round(gz,4)],
                "distance_m":   round(gdist, 4),
                "distance_cm":  round(gdist*100, 2),
            }

        tag_side_m = tag_side_cm / 100.0

        pil_img = Image.open(f.stream).convert("RGB")
        W, H    = pil_img.size

        # Save last upload for local debugging
        pil_img.save("/tmp/last_apriltag_upload.jpg", quality=95)

        # ── AprilTag ground truth ─────────────────────────────────────────────
        poses, K, f_px, f_source, annotated_b64 = detect_apriltags(
            pil_img, tag_side_m, id_obj1, id_obj2, focal_override)

        apriltag_result = None
        if id_obj1 in poses and id_obj2 in poses:
            t0 = poses[id_obj1]["tvec"]
            t1 = poses[id_obj2]["tvec"]
            vec_gt  = [t1[i] - t0[i] for i in range(3)]
            dist_gt = math.sqrt(sum(v**2 for v in vec_gt))
            apriltag_result = {
                "obj1_m":     t0,
                "obj2_m":     t1,
                "vector_m":   [round(v, 4) for v in vec_gt],
                "distance_m":  round(dist_gt, 4),
                "distance_cm": round(dist_gt * 100, 2),
            }
        elif id_obj1 in poses or id_obj2 in poses:
            found = list(poses.keys())
            apriltag_result = {"partial": True, "found_ids": found,
                               "note": f"Only ID(s) {found} detected — need both {id_obj1} and {id_obj2}."}
        else:
            found_any = list(poses.keys())
            apriltag_result = {
                "partial": False,
                "found_ids": found_any,
                "note": ("No AprilTags detected — check lighting/angle."
                         if not found_any else
                         f"Found IDs {found_any} but needed {id_obj1} and {id_obj2}."),
            }

        # ── Model prediction ──────────────────────────────────────────────────
        pred, hidden_tensor, raw_response, err = run_model(
            pil_img, obj1, obj2,
            max_new_tokens=max_new_tok,
            do_sample=do_sample,
            temperature=temperature,
            ref_depth_cm=ref_depth_cm,
        )
        if err:
            return jsonify({
                "error": err, "apriltag": apriltag_result,
                "annotated_b64": annotated_b64, "image_size": [W, H],
                "focal_px": round(f_px, 1), "focal_source": f_source,
            }), 200

        p1 = parse3(pred.get("object_1_translation_m"))
        p2 = parse3(pred.get("object_2_translation_m"))
        pv = parse3(pred.get("vector_object_1_to_2_m"))
        if not p1 or not p2 or not pv:
            return jsonify({
                "error": "Could not parse 3D values", "raw_response": raw_response[:500],
                "apriltag": apriltag_result, "annotated_b64": annotated_b64,
            }), 200

        dist_raw = l2(p1, p2)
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

        # ── Z-anchor (optional): rescale depth to user-provided reference ────────
        # If AprilTag z is available, prefer it as the reference over user input.
        model_anchored = None
        anchor_source  = None
        effective_ref  = None

        at_ref = None
        if apriltag_result and "obj1_m" in apriltag_result:
            at_ref = (apriltag_result["obj1_m"][2] + apriltag_result["obj2_m"][2]) / 2.0

        if use_z_anchor:
            base = model_corrected if model_corrected else model_raw
            if z_scale_mode == "direct" and z_scale_direct and z_scale_direct > 0:
                anchor_source = f"direct ×{z_scale_direct:.3g}"
                anchored = z_anchor_direct(base, z_scale_direct)
                if model_corrected and model_corrected.get("confidence") is not None:
                    anchored["confidence"] = model_corrected["confidence"]
                anchored["anchor_source"] = anchor_source
                model_anchored = anchored
            elif z_scale_mode == "offset" and z_offset_cm_val is not None:
                anchor_source = f"z offset −{z_offset_cm_val:.1f} cm"
                anchored = z_offset(base, z_offset_cm_val / 100.0)
                if model_corrected and model_corrected.get("confidence") is not None:
                    anchored["confidence"] = model_corrected["confidence"]
                anchored["anchor_source"] = anchor_source
                model_anchored = anchored
            else:
                # Ref-depth mode: prefer AprilTag z, fall back to manual ref depth
                if at_ref and at_ref > 0:
                    effective_ref = at_ref
                    anchor_source = "AprilTag z"
                elif ref_depth_cm and ref_depth_cm > 0:
                    effective_ref = ref_depth_cm / 100.0
                    anchor_source = f"user ({ref_depth_cm:.0f} cm)"
                if effective_ref:
                    anchored = z_anchor(base, effective_ref)
                    if model_corrected and model_corrected.get("confidence") is not None:
                        anchored["confidence"] = model_corrected["confidence"]
                    anchored["anchor_source"] = anchor_source
                    model_anchored = anchored

        best = model_anchored if model_anchored else (model_corrected if model_corrected else model_raw)
        comparison = None
        if apriltag_result and "obj1_m" in apriltag_result:
            t0 = apriltag_result["obj1_m"]
            t1 = apriltag_result["obj2_m"]
            comparison = {
                "obj1_pos_error_cm":  round(l2(best["obj1_m"],   t0) * 100, 2),
                "obj2_pos_error_cm":  round(l2(best["obj2_m"],   t1) * 100, 2),
                "vector_l2_error_cm": round(l2(best["vector_m"],  apriltag_result["vector_m"]) * 100, 2),
                "distance_error_cm":  round(abs(best["distance_cm"] - apriltag_result["distance_cm"]), 2),
                "using": "corrected" if model_corrected else "raw",
            }

        # ── Base model (LoRA disabled) ─────────────────────────────────────────
        base_model_result = None
        base_raw_response = None
        if run_base:
            print("Running base model (adapter disabled)…")
            base_pred, base_resp, base_err = run_base_model(
                pil_img, obj1, obj2,
                max_new_tokens=max_new_tok,
                do_sample=do_sample,
                temperature=temperature,
                ref_depth_cm=ref_depth_cm,
            )
            base_raw_response = base_resp
            if base_pred and not base_err:
                bp1 = parse3(base_pred.get("object_1_translation_m"))
                bp2 = parse3(base_pred.get("object_2_translation_m"))
                bpv = parse3(base_pred.get("vector_object_1_to_2_m"))
                if bp1 and bp2 and bpv:
                    bdist = l2(bp1, bp2)
                    base_model_result = {
                        "obj1_m":     [round(x, 4) for x in bp1],
                        "obj2_m":     [round(x, 4) for x in bp2],
                        "vector_m":   [round(x, 4) for x in bpv],
                        "distance_m":  round(bdist, 4),
                        "distance_cm": round(bdist * 100, 2),
                    }
                    # Apply same z-anchor to base model if active
                    if effective_ref and use_z_anchor:
                        base_model_result = z_anchor(base_model_result, effective_ref)
                        base_model_result["anchor_source"] = anchor_source

        # ── per-variant errors vs AprilTag ────────────────────────────────────
        def vs_gt(variant, z_anchored: bool = False):
            if not variant or not apriltag_result or "obj1_m" not in apriltag_result:
                return None
            gv = apriltag_result["vector_m"]
            pv = variant["vector_m"]
            vec_x = round((pv[0] - gv[0]) * 100, 2)
            vec_y = round((pv[1] - gv[1]) * 100, 2)
            vec_z = round((pv[2] - gv[2]) * 100, 2)
            vec_l2 = round(l2(pv, gv) * 100, 2)
            dist_err = round(abs(variant["distance_cm"] - apriltag_result["distance_cm"]), 2)
            # angle between predicted and GT direction vectors
            gv_arr = np.array(gv, dtype=float)
            pv_arr = np.array(pv, dtype=float)
            gv_norm = np.linalg.norm(gv_arr)
            pv_norm = np.linalg.norm(pv_arr)
            if gv_norm > 1e-9 and pv_norm > 1e-9:
                cos_a = float(np.dot(gv_arr, pv_arr) / (gv_norm * pv_norm))
                cos_a = max(-1.0, min(1.0, cos_a))
                angle_deg = round(math.degrees(math.acos(cos_a)), 2)
            else:
                angle_deg = None
            return {
                "vector_l2_error_cm": vec_l2,
                "distance_error_cm":  dist_err,
                # for comparison banner (keep old keys)
                "obj1_pos_error_cm": 0,
                "obj2_pos_error_cm": 0,
                # xyz breakdown + angle
                "vec_x": vec_x, "vec_y": vec_y, "vec_z": vec_z,
                "vec_cm": vec_l2, "dist_cm": dist_err,
                "angle_deg": angle_deg,
                "z_anchored": z_anchored,
            }

        base_z_anchored = bool(base_model_result and base_model_result.get("anchor_source"))
        base_label = f"Base + z-anchor ({anchor_source})" if base_z_anchored else "Base (no FT)"
        all_variants = {
            "base":     {"data": base_model_result, "label": base_label,
                         "err": vs_gt(base_model_result, z_anchored=base_z_anchored)},
            "raw":      {"data": model_raw,         "label": "v6 raw",
                         "err": vs_gt(model_raw,    z_anchored=False)},
            "corrected":{"data": model_corrected,   "label": "v6 + MLP",
                         "err": vs_gt(model_corrected, z_anchored=False)},
            "anchored": {"data": model_anchored,    "label": f"v6 + z-anchor ({anchor_source or '—'})",
                         "err": vs_gt(model_anchored, z_anchored=True)},
        }

        buf = BytesIO(); pil_img.save(buf, format="PNG")
        orig_b64 = base64.b64encode(buf.getvalue()).decode()

        # ── Project model predictions onto annotated image ────────────────────
        def proj_pt(pt_m):
            x, y, z = pt_m
            if z <= 0: return None
            px = int(K[0, 0] * x / z + K[0, 2])
            py = int(K[1, 1] * y / z + K[1, 2])
            if 0 <= px < W and 0 <= py < H:
                return (px, py)
            return None

        def draw_label(arr, text, pt, color):
            x, y = pt
            tw = len(text) * 10 + 6
            cv2.rectangle(arr, (x + 6, y - 18), (x + 6 + tw, y + 4), (0, 0, 0), -1)
            cv2.putText(arr, text, (x + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

        ann_bytes = base64.b64decode(annotated_b64)
        ann_arr   = cv2.imdecode(np.frombuffer(ann_bytes, np.uint8), cv2.IMREAD_COLOR)

        VARIANT_STYLES = {
            "raw":       {"color": (100, 180, 255), "label": "v6"},
            "corrected": {"color": (200,  80, 255), "label": "MLP"},
            "anchored":  {"color": (255, 200,  40), "label": "anchor"},
            "base":      {"color": ( 80, 220, 120), "label": "base"},
        }

        # GT center: midpoint between the two detected AprilTags.
        # Each predicted vector is drawn centered there, so direction and
        # length can be compared directly against the GT arrow.
        if id_obj1 in poses and id_obj2 in poses:
            t1 = poses[id_obj1]["tvec"]; t2 = poses[id_obj2]["tvec"]
            gt_center3d = [(t1[i] + t2[i]) / 2 for i in range(3)]
        else:
            gt_center3d = None

        for key in ["base", "raw", "corrected", "anchored"]:
            var = all_variants.get(key, {})
            d   = var.get("data")
            if not d:
                continue
            style = VARIANT_STYLES[key]
            color = style["color"]
            lbl   = style["label"]
            vec   = d["vector_m"]

            # Center of the predicted arrow: GT midpoint if available,
            # else predicted midpoint between obj1 and obj2.
            if gt_center3d is not None:
                ctr3d = gt_center3d
            else:
                ctr3d = [(d["obj1_m"][i] + d["obj2_m"][i]) / 2 for i in range(3)]

            # Arrow endpoints: center ± vec/2
            p_start = proj_pt([ctr3d[i] - vec[i] / 2 for i in range(3)])
            p_end   = proj_pt([ctr3d[i] + vec[i] / 2 for i in range(3)])
            p_ctr   = proj_pt(ctr3d)

            if p_start is None or p_end is None:
                continue

            dx = p_end[0] - p_start[0]; dy = p_end[1] - p_start[1]
            alen = math.sqrt(dx * dx + dy * dy)
            tip  = max(0.05, min(0.35, 25.0 / (alen + 1e-6)))
            cv2.arrowedLine(ann_arr, p_start, p_end, color, 3, tipLength=tip,
                            line_type=cv2.LINE_AA)
            if p_ctr:
                cv2.circle(ann_arr, p_ctr, 5, (255, 255, 255), -1)
            draw_label(ann_arr, lbl, p_end, color)

        _, enc = cv2.imencode(".jpg", ann_arr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        annotated_b64 = base64.b64encode(enc.tobytes()).decode()

        return jsonify({
            "success":         True,
            "image_size":      [W, H],
            "focal_px":        round(f_px, 1),
            "focal_source":    f_source,
            "object_1":        obj1,
            "object_2":        obj2,
            "params": {
                "use_mlp":      use_mlp and mlp_available,
                "use_z_anchor": use_z_anchor,
                "run_base":     run_base,
                "tag_side_cm":  tag_side_cm,
                "id_obj1": id_obj1, "id_obj2": id_obj2,
                "max_new_tokens": max_new_tok,
                "do_sample":    do_sample,
                "temperature":  temperature,
                "conf_scale":   conf_scale,
                "ref_depth_cm": ref_depth_cm,
            },
            "apriltag":        apriltag_result,
            "human_guess":     human_guess,
            "model_raw":       model_raw,
            "model_corrected": model_corrected,
            "model_anchored":  model_anchored,
            "base_model":      base_model_result,
            "anchor_source":   anchor_source,
            "all_variants":    all_variants,
            "comparison":      vs_gt(best),
            "orig_b64":        orig_b64,
            "annotated_b64":   annotated_b64,
            "raw_response":    raw_response[-800:],
            "base_raw_response": base_raw_response[-400:] if base_raw_response else None,
        }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── embedded HTML ─────────────────────────────────────────────────────────────
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AprilTag Demo — Spatial Vector Prediction</title>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg:       #0d0d1a;
  --card:     #161626;
  --border:   #252540;
  --border2:  #2e2e50;
  --muted:    #475569;
  --sub:      #64748b;
  --text:     #e2e8f0;
  --purple:   #818cf8;
  --blue:     #60a5fa;
  --green:    #4ade80;
  --yellow:   #fbbf24;
  --red:      #f87171;
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
  padding: 28px 16px 60px;
  display: flex; flex-direction: column; align-items: center;
}
h1 {
  font-size: 1.85rem; font-weight: 700;
  background: linear-gradient(135deg, #60a5fa, #a78bfa);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  margin-bottom: 4px; text-align: center;
}
.subtitle { color: var(--sub); font-size: .83rem; margin-bottom: 24px; text-align: center; }

.card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 14px; padding: 22px;
  width: 100%; max-width: 900px; margin-bottom: 16px;
}
.card-title {
  font-size: .74rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; color: var(--purple); margin-bottom: 14px;
}

/* ── drop zone ── */
.dropzone {
  border: 2px dashed var(--border2); border-radius: 10px;
  padding: 26px; text-align: center; cursor: pointer; transition: .2s;
  position: relative;
}
.dropzone:hover, .dropzone.over { border-color: var(--purple); background: #1a1a30; }
.dropzone input[type=file] { position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%; }
.dropzone svg { width:38px;height:38px;stroke:#475569;margin-bottom:8px; }
.dropzone p { color:var(--sub); font-size:.88rem; }
#preview-wrap { display:none; margin-top:12px; }
#preview-wrap img { max-width:100%; border-radius:8px; max-height:300px; object-fit:contain; }

/* ── two-col grid ── */
.grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:14px; }
.grid-3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; }
@media(max-width:600px){ .grid-2,.grid-3{ grid-template-columns:1fr; } }

/* ── form controls ── */
.field label { display:block; font-size:.78rem; color:#94a3b8; margin-bottom:5px; }
.field input[type=text],
.field input[type=number] {
  width:100%; background:#1e1e35; border:1px solid var(--border2);
  border-radius:8px; color:var(--text); padding:8px 11px;
  font-size:.92rem; outline:none; transition:border-color .2s;
}
.field input:focus { border-color: var(--purple); }
.field .hint { font-size:.72rem; color:var(--muted); margin-top:4px; }

/* ── section separator inside card ── */
.section-label {
  font-size:.72rem; font-weight:700; letter-spacing:.08em;
  text-transform:uppercase; color:var(--muted);
  border-top:1px solid var(--border); margin-top:18px;
  padding-top:14px; margin-bottom:10px;
}

/* ── toggle switch ── */
.toggle-row {
  display:flex; align-items:center; justify-content:space-between;
  padding:10px 0; border-bottom:1px solid var(--border);
}
.toggle-row:last-child { border-bottom:none; }
.toggle-info .t-label { font-size:.92rem; font-weight:600; }
.toggle-info .t-desc  { font-size:.76rem; color:var(--sub); margin-top:2px; }
.toggle-switch {
  position:relative; width:44px; height:24px; flex-shrink:0;
}
.toggle-switch input { opacity:0; width:0; height:0; }
.toggle-switch .slider {
  position:absolute; cursor:pointer; inset:0; background:#2e2e50;
  border-radius:24px; transition:.25s;
}
.toggle-switch .slider:before {
  content:''; position:absolute; width:18px; height:18px; background:#fff;
  border-radius:50%; left:3px; top:3px; transition:.25s;
}
.toggle-switch input:checked + .slider { background:#4f46e5; }
.toggle-switch input:checked + .slider:before { transform:translateX(20px); }
.toggle-switch input:disabled + .slider { opacity:.4; cursor:not-allowed; }

/* ── slider row ── */
.slider-row {
  padding: 8px 0;
  border-bottom: 1px solid var(--border);
}
.slider-row:last-child { border-bottom:none; }
.slider-header {
  display:flex; justify-content:space-between; align-items:baseline;
  margin-bottom:6px;
}
.slider-header .s-label { font-size:.9rem; font-weight:600; }
.slider-header .s-val   { font-size:.88rem; color:var(--yellow); font-family:monospace; min-width:60px; text-align:right; }
input[type=range] {
  width:100%; accent-color:#4f46e5; cursor:pointer;
  -webkit-appearance:none; height:6px; border-radius:4px;
  background: linear-gradient(to right, #4f46e5 var(--pct,50%), #2e2e50 var(--pct,50%));
}

/* ── submit ── */
#submit-btn {
  display:block; width:100%; margin-top:18px; padding:13px;
  background:linear-gradient(135deg,#4f46e5,#7c3aed);
  color:#fff; font-size:1rem; font-weight:600;
  border:none; border-radius:10px; cursor:pointer; transition:opacity .2s;
}
#submit-btn:disabled { opacity:.4; cursor:not-allowed; }

/* ── spinner ── */
#spinner { display:none; text-align:center; padding:24px; color:#94a3b8; }
.dot-pulse span {
  display:inline-block; width:8px; height:8px; background:var(--purple);
  border-radius:50%; margin:0 3px;
  animation: dp .9s ease-in-out infinite;
}
.dot-pulse span:nth-child(2){animation-delay:.15s}
.dot-pulse span:nth-child(3){animation-delay:.30s}
@keyframes dp{0%,80%,100%{transform:scale(.7);opacity:.5}40%{transform:scale(1.1);opacity:1}}

/* ── results ── */
#results { display:none; width:100%; max-width:900px; }

/* ── params echo ── */
.params-row {
  display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px;
}
.param-chip {
  background:#1e1e35; border:1px solid var(--border2);
  border-radius:20px; padding:3px 10px;
  font-size:.75rem; color:#94a3b8;
}
.param-chip span { color:var(--text); font-weight:600; }

/* ── comparison banner ── */
.cmp-banner { border-radius:12px; padding:16px 18px; margin-bottom:14px; font-size:.9rem; }
.cmp-banner.good  { background:#052e16; border:1px solid #16a34a; }
.cmp-banner.ok    { background:#1c1207; border:1px solid #ca8a04; }
.cmp-banner.poor  { background:#1c0505; border:1px solid #dc2626; }
.cmp-headline { font-size:1.2rem; font-weight:700; margin-bottom:10px; }
.cmp-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:8px; }
.cmp-cell { background:rgba(255,255,255,.05); border-radius:8px; padding:9px 11px; }
.cmp-cell .metric { font-size:.7rem; color:#94a3b8; text-transform:uppercase; letter-spacing:.06em; }
.cmp-cell .val { font-size:1.25rem; font-weight:700; margin-top:2px; }
.val.green{color:var(--green)} .val.yellow{color:var(--yellow)} .val.red{color:var(--red)}

/* ── side-by-side result boxes ── */
.side-by-side { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media(max-width:580px){.side-by-side{grid-template-columns:1fr}}

.result-box { background:#1a1a2e; border:1px solid var(--border); border-radius:10px; padding:14px; }
.box-title { font-size:.75rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; margin-bottom:11px; }
.box-title.green{color:var(--green)} .box-title.blue{color:var(--blue)} .box-title.purple{color:#c084fc)}

.kv { display:flex; justify-content:space-between; align-items:baseline;
      margin-bottom:6px; font-size:.86rem; flex-wrap:wrap; gap:3px; }
.kv .k { color:#94a3b8; white-space:nowrap; }
.kv .v { font-family:monospace; font-size:.82rem; text-align:right; }
.kv .dist-v { font-size:1.05rem; font-weight:700; color:var(--yellow); }
.divider { border-top:1px solid var(--border); margin:8px 0; }

.tag-warn {
  padding:11px 13px; background:#1c0d00;
  border:1px solid #92400e; border-radius:8px;
  color:var(--yellow); font-size:.85rem; margin-bottom:10px;
}
.conf-badge {
  display:inline-block; padding:2px 9px; border-radius:20px;
  font-size:.75rem; font-weight:700; margin-left:6px;
}
.conf-high  {background:#052e16;color:var(--green);border:1px solid #16a34a}
.conf-mid   {background:#1c1207;color:var(--yellow);border:1px solid #ca8a04}
.conf-low   {background:#1c0505;color:var(--red);border:1px solid #dc2626}

/* ── image tabs ── */
.img-tabs { display:flex; gap:8px; margin-bottom:10px; flex-wrap:wrap; }
.tab-btn {
  padding:5px 13px; border-radius:20px; border:1px solid var(--border2);
  background:#1e1e35; color:#94a3b8; font-size:.8rem; cursor:pointer; transition:.15s;
}
.tab-btn.active { background:#4f46e5; border-color:#4f46e5; color:#fff; }
.img-panel { display:none; }
.img-panel.active { display:block; }
.img-panel img { max-width:100%; border-radius:8px; max-height:440px; object-fit:contain; }
#viz-canvas { width:100%; border-radius:8px; background:#0a0a14; display:block; }

/* ── variants table ── */
#variants-table th {
  background: #1e1e35; color: #94a3b8; font-size:.72rem;
  letter-spacing:.06em; text-transform:uppercase;
  padding: 8px 10px; border-bottom: 1px solid var(--border2);
  white-space: nowrap; text-align: center;
}
#variants-table th.row-label { text-align:left; }
#variants-table td {
  padding: 7px 10px; border-bottom: 1px solid var(--border);
  text-align: center; font-family: monospace; font-size:.82rem;
}
#variants-table td.row-label {
  text-align:left; font-family:sans-serif; font-weight:600;
  font-size:.83rem; color: var(--text); white-space:nowrap;
}
#variants-table tr:last-child td { border-bottom: none; }
#variants-table tr.gt-row td { color: var(--green); background: rgba(34,197,94,.06); }
#variants-table tr.best-row td { background: rgba(251,191,36,.06); }
.err-good { color: var(--green) }
.err-ok   { color: var(--yellow) }
.err-bad  { color: var(--red) }

/* ── raw response ── */
details summary {
  cursor:pointer; font-size:.78rem; color:var(--muted);
  padding:4px 0; user-select:none;
}
details pre {
  margin-top:6px; background:#111125; border-radius:8px; padding:11px;
  font-size:.76rem; color:#94a3b8; white-space:pre-wrap; word-break:break-all;
  max-height:180px; overflow-y:auto;
}
</style>
</head>
<body>

<h1>AprilTag Demo</h1>
<p class="subtitle">36h11 · ID&thinsp;0&nbsp;= obj&thinsp;1 &nbsp;|&nbsp; ID&thinsp;1&nbsp;= obj&thinsp;2 &nbsp;·&nbsp; v6 LoRA + MLP correction</p>

<!-- ══ Upload + object names ══ -->
<div class="card">
  <div class="card-title">Photo &amp; Objects</div>

  <div class="dropzone" id="dz">
    <input type="file" id="file-input" accept="image/*">
    <svg viewBox="0 0 24 24" fill="none" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <rect x="3" y="3" width="18" height="18" rx="3"/>
      <circle cx="8.5" cy="8.5" r="1.5"/>
      <polyline points="21 15 16 10 5 21"/>
    </svg>
    <p>Click or drag a photo here</p>
    <p style="font-size:.73rem;margin-top:3px;color:#475569">JPEG / PNG · max 50 MB</p>
  </div>
  <div id="preview-wrap"><img id="preview-img"></div>

  <div class="grid-2" style="margin-top:16px">
    <div class="field">
      <label>Object 1 name <span style="color:#4ade80">(tag ID&thinsp;0)</span></label>
      <input id="obj1" type="text" value="coke cola">
      <div class="hint">Stick tag ID 0 on this object</div>
    </div>
    <div class="field">
      <label>Object 2 name <span style="color:#60a5fa">(tag ID&thinsp;1)</span></label>
      <input id="obj2" type="text" value="fanta">
      <div class="hint">Stick tag ID 1 on this object</div>
    </div>
  </div>

  <!-- Human guess -->
  <div style="margin-top:16px">
    <div class="section-label" style="margin-top:0;border-top:none;padding-top:0">Your Guess — vector from obj 1 → obj 2 in metres (optional)</div>
    <div class="grid-3" style="margin-top:8px">
      <div class="field">
        <label>X (right+)</label>
        <input id="guess-x" type="number" step="0.01" placeholder="e.g. 0.20">
      </div>
      <div class="field">
        <label>Y (down+)</label>
        <input id="guess-y" type="number" step="0.01" placeholder="e.g. 0.00">
      </div>
      <div class="field">
        <label>Z (fwd+)</label>
        <input id="guess-z" type="number" step="0.01" placeholder="e.g. 0.05">
      </div>
    </div>
  </div>

  <button id="submit-btn" disabled>Run prediction</button>
</div>

<!-- ══ Parameters panel ══ -->
<div class="card">
  <div class="card-title">Parameters</div>

  <!-- Toggles -->
  <div class="section-label" style="margin-top:0;border-top:none;padding-top:0">Model</div>

  <div class="toggle-row">
    <div class="toggle-info">
      <div class="t-label">MLP Correction</div>
      <div class="t-desc">Post-processing network that reduces systematic bias using internal hidden states</div>
    </div>
    <label class="toggle-switch">
      <input type="checkbox" id="p-use-mlp">
      <span class="slider"></span>
    </label>
  </div>

  <div class="toggle-row">
    <div class="toggle-info">
      <div class="t-label">Base Model Comparison</div>
      <div class="t-desc">Also run Qwen3-VL-8B with LoRA disabled — shows how much fine-tuning helped. Adds ~30s per inference.</div>
    </div>
    <label class="toggle-switch">
      <input type="checkbox" id="p-run-base">
      <span class="slider"></span>
    </label>
  </div>

  <div class="toggle-row">
    <div class="toggle-info">
      <div class="t-label">Z-Anchor (depth scale)</div>
      <div class="t-desc">Rescale all depth predictions to match the reference depth (AprilTag z if detected, else manual input)</div>
    </div>
    <label class="toggle-switch">
      <input type="checkbox" id="p-use-z-anchor">
      <span class="slider"></span>
    </label>
  </div>

  <div class="toggle-row">
    <div class="toggle-info">
      <div class="t-label">Sampling (do_sample)</div>
      <div class="t-desc">Enable stochastic generation — off = greedy decoding (deterministic)</div>
    </div>
    <label class="toggle-switch">
      <input type="checkbox" id="p-do-sample">
      <span class="slider"></span>
    </label>
  </div>

  <!-- Sliders -->
  <div class="slider-row" style="margin-top:10px">
    <div class="slider-header">
      <span class="s-label">Max new tokens</span>
      <span class="s-val" id="lbl-max-tok">512</span>
    </div>
    <input type="range" id="p-max-tok" min="256" max="1024" step="32" value="512"
           oninput="syncSlider(this,'lbl-max-tok',v=>v)">
  </div>

  <div class="slider-row" id="temp-row" style="opacity:.35;pointer-events:none">
    <div class="slider-header">
      <span class="s-label">Temperature</span>
      <span class="s-val" id="lbl-temp">1.0</span>
    </div>
    <input type="range" id="p-temp" min="0.1" max="2.0" step="0.05" value="1.0"
           oninput="syncSlider(this,'lbl-temp',v=>parseFloat(v).toFixed(2))">
  </div>

  <div class="slider-row">
    <div class="slider-header">
      <span class="s-label">Confidence scale</span>
      <span class="s-val" id="lbl-conf-scale">0.050</span>
    </div>
    <input type="range" id="p-conf-scale" min="0.01" max="0.20" step="0.005" value="0.05"
           oninput="syncSlider(this,'lbl-conf-scale',v=>parseFloat(v).toFixed(3))">
    <div style="font-size:.72rem;color:var(--muted);margin-top:4px">
      conf = exp(−error / scale) &nbsp;·&nbsp; lower = stricter scoring
    </div>
  </div>

  <!-- AprilTag section -->
  <div class="section-label">AprilTag</div>

  <div class="grid-2">
    <div class="field">
      <label>Tag side length (cm)</label>
      <input type="number" id="p-tag-side" value="3.0" min="0.5" max="30" step="0.1">
      <div class="hint">Physical printed side of the square</div>
    </div>
    <div class="field" style="display:grid;grid-template-columns:1fr 1fr;gap:8px;align-content:start">
      <div>
        <label>ID for obj 1</label>
        <input type="number" id="p-id-obj1" value="0" min="0" max="999" step="1">
      </div>
      <div>
        <label>ID for obj 2</label>
        <input type="number" id="p-id-obj2" value="1" min="0" max="999" step="1">
      </div>
      <div class="hint" style="grid-column:1/-1">Tag IDs assigned to each object</div>
    </div>
  </div>

  <!-- Camera section -->
  <div class="section-label">Camera &amp; Depth Reference</div>

  <div class="grid-2">
    <div class="field">
      <label>Z-scale input mode</label>
      <div style="display:flex;gap:0;margin-bottom:8px;border-radius:6px;overflow:hidden;border:1px solid var(--border)">
        <button id="btn-mode-ref" onclick="setZMode('ref')"
          style="flex:1;padding:6px 0;font-size:.8rem;font-weight:600;border:none;cursor:pointer;
                 background:var(--accent);color:#fff;transition:.15s">
          Ref depth
        </button>
        <button id="btn-mode-direct" onclick="setZMode('direct')"
          style="flex:1;padding:6px 0;font-size:.8rem;font-weight:600;border:none;cursor:pointer;
                 background:var(--bg-card);color:var(--muted);transition:.15s">
          Direct scale
        </button>
        <button id="btn-mode-offset" onclick="setZMode('offset')"
          style="flex:1;padding:6px 0;font-size:.8rem;font-weight:600;border:none;cursor:pointer;
                 background:var(--bg-card);color:var(--muted);transition:.15s">
          Z offset
        </button>
      </div>

      <div id="z-ref-wrap">
        <input type="number" id="p-ref-depth" placeholder="e.g. 60" min="5" max="500" step="1">
        <div class="hint">Approx distance to objects (cm). AprilTag z overrides this if detected.</div>
      </div>
      <div id="z-direct-wrap" style="display:none">
        <input type="number" id="p-z-scale" placeholder="e.g. 1.5" min="0.05" max="20" step="0.05">
        <div class="hint">Multiply all predicted x/y/z by this factor directly.</div>
      </div>
      <div id="z-offset-wrap" style="display:none">
        <input type="number" id="p-z-offset" placeholder="e.g. 20" step="1">
        <div class="hint">Subtract this fixed value (cm) from predicted z depth of both objects.</div>
      </div>
    </div>
    <div class="field">
      <label>Focal length override (px) <span style="color:#6b7280;font-size:.75rem">— default: iPhone 13 mini (26mm)</span></label>
      <input type="number" id="p-focal" placeholder="auto (iPhone 13 mini 26mm equiv)" min="100" max="30000" step="10">
      <div class="hint">Leave blank to auto-detect from EXIF</div>
    </div>
  </div>
</div>

<!-- ── Spinner ── -->
<div id="spinner">
  <div class="dot-pulse"><span></span><span></span><span></span></div>
  <p style="margin-top:10px;font-size:.88rem">Running AprilTag detection + model inference…</p>
</div>

<!-- ── Results ── -->
<div id="results">

  <!-- params echo -->
  <div class="card" id="params-echo-card" style="display:none;padding:14px 22px">
    <div id="params-row" class="params-row"></div>
  </div>

  <!-- comparison banner -->
  <div class="card" id="cmp-card" style="display:none">
    <div class="card-title">Comparison — AprilTag vs Model</div>
    <div id="cmp-banner" class="cmp-banner">
      <div class="headline cmp-headline" id="cmp-headline"></div>
      <div class="cmp-grid" id="cmp-grid"></div>
    </div>
  </div>

  <!-- all-variants table -->
  <div class="card" id="variants-card" style="display:none">
    <div class="card-title">All Predictions Compared</div>
    <div style="overflow-x:auto">
      <table id="variants-table" style="width:100%;border-collapse:collapse;font-size:.85rem">
        <thead id="variants-thead"></thead>
        <tbody id="variants-tbody"></tbody>
      </table>
    </div>
  </div>

  <!-- side-by-side -->
  <div class="card">
    <div class="card-title">Results</div>
    <div id="tag-warn-box" class="tag-warn" style="display:none"></div>
    <div class="side-by-side">
      <div class="result-box">
        <div class="box-title green">AprilTag Ground Truth</div>
        <div id="tag-body"><p style="color:var(--muted);font-size:.85rem">Tags not detected.</p></div>
      </div>
      <div class="result-box">
        <div class="box-title blue" id="model-box-title">Model Prediction</div>
        <div id="model-body"></div>
      </div>
    </div>

    <div id="guess-card" style="display:none;margin-top:12px">
      <div class="result-box" style="border-color:#7c3aed">
        <div class="box-title" style="color:#a78bfa">Your Guess</div>
        <div id="guess-body"></div>
      </div>
    </div>

    <div id="raw-model-wrap" style="margin-top:12px;display:none">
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
      <button class="tab-btn active" onclick="showTab('annotated')">AprilTag overlay</button>
      <button class="tab-btn" onclick="showTab('original')">Original photo</button>
      <button class="tab-btn" onclick="showTab('canvas')">Model viz</button>
    </div>
    <div class="img-panel active" id="tab-annotated"><img id="annotated-img" src="" alt="annotated"></div>
    <div class="img-panel" id="tab-original"><img id="original-img" src="" alt="original"></div>
    <div class="img-panel" id="tab-canvas"><canvas id="viz-canvas" width="860" height="540"></canvas></div>
  </div>

  <!-- raw response -->
  <div class="card">
    <div class="card-title">Raw Model Response</div>
    <details>
      <summary>Show full response text</summary>
      <pre id="raw-response-text"></pre>
    </details>
  </div>
</div>

<script>
// ── file input ────────────────────────────────────────────────────────────────
const dz = document.getElementById('dz');
const fi = document.getElementById('file-input');
const previewWrap = document.getElementById('preview-wrap');
const previewImg  = document.getElementById('preview-img');
const submitBtn   = document.getElementById('submit-btn');
let selectedFile  = null;

fi.addEventListener('change', () => { if (fi.files[0]) loadFile(fi.files[0]); });
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('over'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('over');
  if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
});
function loadFile(f) {
  selectedFile = f;
  const r = new FileReader();
  r.onload = e => { previewImg.src = e.target.result; previewWrap.style.display = 'block'; };
  r.readAsDataURL(f);
  submitBtn.disabled = false;
}

// ── z-scale mode toggle ───────────────────────────────────────────────────────
let zMode = 'ref';  // 'ref' | 'direct' | 'offset'
function setZMode(mode) {
  zMode = mode;
  const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#7c83fd';
  ['ref','direct','offset'].forEach(m => {
    const btn  = document.getElementById('btn-mode-' + m);
    const wrap = document.getElementById('z-' + m + '-wrap');
    const active = m === mode;
    btn.style.background = active ? accent         : 'var(--bg-card)';
    btn.style.color      = active ? '#fff'         : 'var(--muted)';
    wrap.style.display   = active ? ''             : 'none';
  });
}

// ── slider sync (fill + label) ────────────────────────────────────────────────
function syncSlider(el, lblId, fmt) {
  document.getElementById(lblId).textContent = fmt(el.value);
  const pct = ((el.value - el.min) / (el.max - el.min) * 100).toFixed(1) + '%';
  el.style.setProperty('--pct', pct);
}
// init fills on load
document.querySelectorAll('input[type=range]').forEach(el => {
  const lbl = el.getAttribute('oninput').match(/'([^']+)'/)?.[1];
  if (lbl) { const ev = new Event('input'); el.dispatchEvent(ev); }
});

// ── sampling toggle enables temperature slider ────────────────────────────────
document.getElementById('p-do-sample').addEventListener('change', function() {
  const row = document.getElementById('temp-row');
  row.style.opacity    = this.checked ? '1' : '.35';
  row.style.pointerEvents = this.checked ? 'auto' : 'none';
});

// ── MLP toggle: disable when unavailable ─────────────────────────────────────
fetch('/health').then(r=>r.json()).then(d => {
  if (!d.mlp_available) {
    const cb = document.getElementById('p-use-mlp');
    cb.checked = false; cb.disabled = true;
    cb.closest('.toggle-row').querySelector('.t-desc').textContent =
      'MLP checkpoint not found — unavailable';
  }
});

// ── submit ────────────────────────────────────────────────────────────────────
submitBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  const obj1 = document.getElementById('obj1').value.trim();
  const obj2 = document.getElementById('obj2').value.trim();
  if (!obj1 || !obj2) { alert('Enter both object names.'); return; }

  submitBtn.disabled = true;
  document.getElementById('spinner').style.display = 'block';
  document.getElementById('results').style.display = 'none';

  const fd = new FormData();
  fd.append('image',          selectedFile);
  fd.append('object_1',       obj1);
  fd.append('object_2',       obj2);
  const gx = document.getElementById('guess-x').value.trim();
  const gy = document.getElementById('guess-y').value.trim();
  const gz = document.getElementById('guess-z').value.trim();
  if (gx && gy && gz) { fd.append('guess_x',gx); fd.append('guess_y',gy); fd.append('guess_z',gz); }
  fd.append('use_mlp',        document.getElementById('p-use-mlp').checked);
  fd.append('run_base',       document.getElementById('p-run-base').checked);
  fd.append('use_z_anchor',   document.getElementById('p-use-z-anchor').checked);
  fd.append('do_sample',      document.getElementById('p-do-sample').checked);
  fd.append('max_new_tokens', document.getElementById('p-max-tok').value);
  fd.append('temperature',    document.getElementById('p-temp').value);
  fd.append('conf_scale',     document.getElementById('p-conf-scale').value);
  fd.append('tag_side_cm',    document.getElementById('p-tag-side').value);
  fd.append('id_obj1',        document.getElementById('p-id-obj1').value);
  fd.append('id_obj2',        document.getElementById('p-id-obj2').value);
  const focal    = document.getElementById('p-focal').value.trim();
  if (focal) fd.append('focal_px', focal);
  fd.append('z_scale_mode', zMode);
  if (zMode === 'ref') {
    const refDepth = document.getElementById('p-ref-depth').value.trim();
    if (refDepth) fd.append('ref_depth_cm', refDepth);
  } else if (zMode === 'direct') {
    const directScale = document.getElementById('p-z-scale').value.trim();
    if (directScale) fd.append('z_scale_direct', directScale);
  } else if (zMode === 'offset') {
    const zOff = document.getElementById('p-z-offset').value.trim();
    if (zOff) fd.append('z_offset_cm', zOff);
  }

  try {
    const res  = await fetch('/predict', { method:'POST', body:fd });
    const data = await res.json();
    renderResults(data);
  } catch(e) {
    alert('Request failed: ' + e);
  } finally {
    submitBtn.disabled = false;
    document.getElementById('spinner').style.display = 'none';
  }
});

// ── tab switching ─────────────────────────────────────────────────────────────
const TAB_NAMES = ['annotated','original','canvas'];
function showTab(name) {
  document.querySelectorAll('.tab-btn').forEach((b,i) =>
    b.classList.toggle('active', TAB_NAMES[i] === name));
  document.querySelectorAll('.img-panel').forEach(p => p.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
}

// ── helpers ───────────────────────────────────────────────────────────────────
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
       + `<div class="divider"></div>`
       + `<div class="kv"><span class="k">Distance</span>
            <span class="v dist-v">${(d.distance_m*100).toFixed(1)} cm</span></div>`;
}
function errColor(e) { return e < 3 ? 'green' : e < 8 ? 'yellow' : 'red'; }

// ── render ────────────────────────────────────────────────────────────────────
function renderResults(data) {
  document.getElementById('results').style.display = 'block';

  // Top-level error (model failed, AprilTag may still have results)
  if (data.error) {
    document.getElementById('model-box-title').textContent = 'Model Error';
    document.getElementById('model-box-title').className = 'box-title';
    document.getElementById('model-box-title').style.color = 'var(--red)';
    document.getElementById('model-body').innerHTML =
      `<p style="color:var(--red);font-size:.85rem;margin-bottom:6px">${data.error}</p>` +
      (data.raw_response
        ? `<pre style="font-size:.72rem;color:#94a3b8;white-space:pre-wrap;word-break:break-all;max-height:120px;overflow-y:auto;background:#111125;border-radius:6px;padding:8px">${data.raw_response}</pre>`
        : '');
    // Still render AprilTag if present
    if (data.annotated_b64) document.getElementById('annotated-img').src = 'data:image/png;base64,' + data.annotated_b64;
    if (data.orig_b64)      document.getElementById('original-img').src  = 'data:image/png;base64,' + data.orig_b64;
    const at = data.apriltag;
    if (at && at.obj1_m) {
      document.getElementById('tag-warn-box').style.display = 'none';
      document.getElementById('tag-body').innerHTML = poseBlock(at);
    }
    return;
  }

  // Images
  if (data.annotated_b64) document.getElementById('annotated-img').src = 'data:image/png;base64,' + data.annotated_b64;
  if (data.orig_b64)      document.getElementById('original-img').src  = 'data:image/png;base64,' + data.orig_b64;

  // Params echo
  if (data.params) {
    const p = data.params;
    const chips = [
      `MLP: <span>${p.use_mlp ? 'ON' : 'OFF'}</span>`,
      `Z-anchor: <span>${p.use_z_anchor !== false ? 'ON' : 'OFF'}</span>`,
      `Tokens: <span>${p.max_new_tokens}</span>`,
      `Sampling: <span>${p.do_sample ? p.temperature.toFixed(2) + '°' : 'greedy'}</span>`,
      `Conf scale: <span>${p.conf_scale}</span>`,
      `Tag side: <span>${p.tag_side_cm} cm</span>`,
      `Tag IDs: <span>${p.id_obj1}→${p.id_obj2}</span>`,
      `Focal: <span>${data.focal_px} px</span> <span style="color:var(--muted)">(${data.focal_source})</span>`,
      data.anchor_source
        ? `Z-anchor: <span style="color:var(--yellow)">${data.anchor_source}</span>`
        : `Z-anchor: <span style="color:var(--muted)">none</span>`,
    ];
    document.getElementById('params-row').innerHTML =
      chips.map(c => `<div class="param-chip">${c}</div>`).join('');
    document.getElementById('params-echo-card').style.display = 'block';
  }

  // AprilTag ground truth
  const at      = data.apriltag;
  const tagBody = document.getElementById('tag-body');
  const tagWarn = document.getElementById('tag-warn-box');
  if (at && at.obj1_m) {
    tagWarn.style.display = 'none';
    tagBody.innerHTML = poseBlock(at);
  } else {
    tagWarn.style.display = 'block';
    tagWarn.textContent = at ? (at.note || 'Tags not detected.') : 'Detection failed.';
    tagBody.innerHTML = '<p style="color:var(--muted);font-size:.85rem">No reference available.</p>';
  }

  // Human guess
  const guessCard = document.getElementById('guess-card');
  const hg = data.human_guess;
  if (hg) {
    guessCard.style.display = 'block';
    const at = data.apriltag;
    let errHtml = '';
    if (at && at.obj1_m) {
      const gv = at.vector_m, pv = hg.vector_m;
      const vecErr = Math.sqrt([0,1,2].reduce((s,i)=>(s+(pv[i]-gv[i])**2),0))*100;
      const distErr = Math.abs(hg.distance_cm - at.distance_cm);
      const grade = vecErr < 3 ? 'good' : vecErr < 8 ? 'ok' : 'poor';
      errHtml = `<div class="cmp-banner ${grade}" style="margin-top:10px;border-radius:6px;padding:6px 10px">
        Vec L2 error: <b>${vecErr.toFixed(1)} cm</b> &nbsp;·&nbsp; Distance error: <b>${distErr.toFixed(1)} cm</b>
      </div>`;
    }
    document.getElementById('guess-body').innerHTML =
      kv('Vector 1→2', vec3(hg.vector_m)) +
      `<div class="kv"><span class="k">Distance</span><span class="v dist-v">${hg.distance_cm.toFixed(1)} cm</span></div>` +
      errHtml;
  } else {
    guessCard.style.display = 'none';
  }

  // Model prediction — show best available: anchored > corrected > raw
  const ma = data.model_anchored, mc = data.model_corrected, mr = data.model_raw;
  const best = ma || mc || mr;
  const titleEl = document.getElementById('model-box-title');
  const bodyEl  = document.getElementById('model-body');

  let badge = '';
  const confSrc = ma || mc;
  if (confSrc && confSrc.confidence != null) {
    const cls = confSrc.confidence >= 70 ? 'conf-high' : confSrc.confidence >= 40 ? 'conf-mid' : 'conf-low';
    badge = `<span class="conf-badge ${cls}">${confSrc.confidence}%</span>`;
  }

  if (ma) {
    const anchorLabel = ma.anchor_source ? ` · z⚓${ma.anchor_source}` : ' · z-anchored';
    const scaleInfo = ma.anchor_scale != null
      ? `<div style="font-size:.72rem;color:var(--yellow);margin-bottom:8px">
           depth scale applied: ×${ma.anchor_scale} &nbsp;(${anchorLabel.trim()})
         </div>` : '';
    titleEl.className = 'box-title';
    titleEl.style.color = '#fbbf24';
    titleEl.innerHTML = 'Model (z-anchored)' + badge;
    bodyEl.innerHTML  = scaleInfo + poseBlock(ma);
  } else if (mc) {
    titleEl.className = 'box-title purple';
    titleEl.style.color = '';
    titleEl.innerHTML = 'Model (v6 + MLP)' + badge;
    bodyEl.innerHTML  = poseBlock(mc);
  } else {
    titleEl.className = 'box-title blue';
    titleEl.style.color = '';
    titleEl.innerHTML = 'Model (v6 raw)';
    if (best) {
      bodyEl.innerHTML = poseBlock(best);
    } else {
      titleEl.style.color = 'var(--red)';
      bodyEl.innerHTML =
        `<p style="color:var(--red);font-size:.85rem;margin-bottom:6px">Could not parse model output.</p>` +
        (data.raw_response
          ? `<pre style="font-size:.72rem;color:#94a3b8;white-space:pre-wrap;word-break:break-all;max-height:120px;overflow-y:auto;background:#111125;border-radius:6px;padding:8px">${data.raw_response}</pre>`
          : '');
    }
  }

  // Collapsible: show what came before anchoring
  const preAnchor = mc || mr;
  if (preAnchor && (ma || mc)) {
    document.getElementById('raw-model-wrap').style.display = 'block';
    const preLabel = ma && mc ? 'Before z-anchor (MLP corrected)'
                   : ma        ? 'Before z-anchor (raw v6)'
                   :             'Raw v6 (before MLP)';
    document.getElementById('raw-model-wrap').querySelector('summary').textContent = preLabel;
    document.getElementById('raw-model-body').innerHTML =
      `<div class="result-box" style="background:#111125">${poseBlock(preAnchor)}</div>`;
  } else {
    document.getElementById('raw-model-wrap').style.display = 'none';
  }

  // Comparison
  const cmpCard = document.getElementById('cmp-card');
  if (data.comparison && at && at.obj1_m) {
    cmpCard.style.display = 'block';
    const c   = data.comparison;
    const ve  = c.vector_l2_error_cm;
    const grade = ve < 3 ? 'good' : ve < 8 ? 'ok' : 'poor';
    document.getElementById('cmp-banner').className = 'cmp-banner ' + grade;
    document.getElementById('cmp-headline').textContent =
      (ve < 3 ? '✓ Excellent' : ve < 8 ? '~ Acceptable' : '✗ Poor') +
      ` — vector L2 error: ${ve.toFixed(1)} cm  ·  using ${c.using} prediction`;
    document.getElementById('cmp-grid').innerHTML = [
      { label: 'Obj 1 position', val: c.obj1_pos_error_cm },
      { label: 'Obj 2 position', val: c.obj2_pos_error_cm },
      { label: 'Vector L2',      val: c.vector_l2_error_cm },
      { label: 'Distance',       val: c.distance_error_cm },
    ].map(m => `<div class="cmp-cell">
      <div class="metric">${m.label}</div>
      <div class="val ${errColor(m.val)}">${m.val.toFixed(1)} cm</div>
    </div>`).join('');
  } else {
    cmpCard.style.display = 'none';
  }

  // All-variants comparison table
  renderVariantsTable(data);

  // Raw response
  document.getElementById('raw-response-text').textContent = data.raw_response || '';
  if (data.base_raw_response) {
    document.getElementById('raw-response-text').textContent +=
      '\n\n── Base model ──\n' + data.base_raw_response;
  }

  // Canvas viz
  if (best) drawViz(data);
  showTab('annotated');
}

// ── all-variants table ────────────────────────────────────────────────────────
function renderVariantsTable(data) {
  const card = document.getElementById('variants-card');
  const av   = data.all_variants;
  if (!av) { card.style.display = 'none'; return; }

  // Collect variants that have data
  const ORDER = ['base','raw','corrected','anchored'];
  const variants = ORDER.map(k => ({ key: k, ...av[k] })).filter(v => v.data);
  if (variants.length < 2) { card.style.display = 'none'; return; }

  card.style.display = 'block';

  const hasGT = data.apriltag && data.apriltag.obj1_m;
  const gt    = data.apriltag;

  // Find best vec error variant (for highlighting)
  let bestKey = null, bestVec = Infinity;
  variants.forEach(v => {
    if (v.err && v.err.vec_cm < bestVec) { bestVec = v.err.vec_cm; bestKey = v.key; }
  });

  function ecls(val) {
    if (val == null) return '';
    return val < 3 ? 'err-good' : val < 8 ? 'err-ok' : 'err-bad';
  }
  function td(val, cls='') {
    return val != null
      ? `<td class="${cls}">${val.toFixed(1)}</td>`
      : `<td>—</td>`;
  }

  // Header
  const errCols = hasGT ? ['Δvec x','Δvec y','Δvec z','Vec L2 err','Dist err','Angle err (°)'] : [];
  const colLabels = ['Obj 1 z (cm)', 'Obj 2 z (cm)', 'Distance (cm)', ...errCols];
  document.getElementById('variants-thead').innerHTML =
    `<tr><th class="row-label">Variant</th>${colLabels.map(l=>`<th>${l}</th>`).join('')}</tr>`;

  // GT row
  let rows = '';
  if (hasGT) {
    const dashCols = errCols.map(() => '<td>—</td>').join('');
    rows += `<tr class="gt-row">
      <td class="row-label">✓ AprilTag GT</td>
      <td>${(gt.obj1_m[2]*100).toFixed(1)}</td>
      <td>${(gt.obj2_m[2]*100).toFixed(1)}</td>
      <td>${gt.distance_cm.toFixed(1)}</td>
      ${dashCols}
    </tr>`;
  }

  // Variant rows
  variants.forEach(v => {
    const d   = v.data;
    const e   = v.err;
    const isBest = v.key === bestKey && hasGT;
    const cls = isBest ? 'best-row' : '';
    const star = isBest ? ' ★' : '';

    function signedTd(val) {
      if (val == null) return '<td>—</td>';
      const abs = Math.abs(val);
      const c = abs < 2 ? 'err-good' : abs < 5 ? 'err-ok' : 'err-bad';
      const sign = val >= 0 ? '+' : '';
      return `<td class="${c}">${sign}${val.toFixed(1)}</td>`;
    }

    function angleTd(val) {
      if (val == null) return '<td>—</td>';
      const c = val < 5 ? 'err-good' : val < 15 ? 'err-ok' : 'err-bad';
      return `<td class="${c}">${val.toFixed(1)}°</td>`;
    }
    const errTds = hasGT
      ? signedTd(e?.vec_x)
      + signedTd(e?.vec_y)
      + signedTd(e?.vec_z)
      + td(e?.vec_cm,  ecls(e?.vec_cm))
      + td(e?.dist_cm, ecls(e?.dist_cm))
      + angleTd(e?.angle_deg)
      : '';

    rows += `<tr class="${cls}">
      <td class="row-label">${v.label}${star}</td>
      <td>${(d.obj1_m[2]*100).toFixed(1)}</td>
      <td>${(d.obj2_m[2]*100).toFixed(1)}</td>
      <td>${d.distance_cm.toFixed(1)}</td>
      ${errTds}
    </tr>`;
  });

  document.getElementById('variants-tbody').innerHTML = rows;
}

// ── canvas viz ────────────────────────────────────────────────────────────────
function drawViz(data) {
  const canvas = document.getElementById('viz-canvas');
  const ctx    = canvas.getContext('2d');
  const CW = canvas.width, CH = canvas.height;
  ctx.clearRect(0, 0, CW, CH);

  const bg = new Image();
  bg.onload = () => {
    const scale = Math.min(CW / bg.width, CH / bg.height);
    const iw = bg.width * scale, ih = bg.height * scale;
    const ox = (CW - iw) / 2, oy = (CH - ih) / 2;
    ctx.drawImage(bg, ox, oy, iw, ih);

    const fPx = data.focal_px || Math.max(bg.width, bg.height);
    const imgW = bg.width, imgH = bg.height;

    function project(p) {
      const xi = fPx * p[0] / p[2] + imgW / 2;
      const yi = fPx * p[1] / p[2] + imgH / 2;
      return [ox + xi * scale, oy + yi * scale];
    }
    function dotR(z) {
      return Math.round(Math.max(6, 18 - Math.min(1, Math.max(0, (z - 0.30) / 0.90)) * 12));
    }
    function dot(pos, color, label) {
      if (!pos || pos[2] <= 0) return;
      const [cx, cy] = project(pos), r = dotR(pos[2]);
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI*2);
      ctx.fillStyle = color; ctx.globalAlpha = .82; ctx.fill();
      ctx.globalAlpha = 1; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
      ctx.fillStyle = '#fff'; ctx.font = `bold ${Math.max(10,r-2)}px sans-serif`;
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(label, cx, cy);
    }
    function arrow(a, b, color) {
      if (!a || !b || a[2]<=0 || b[2]<=0) return;
      const [x1,y1] = project(a), [x2,y2] = project(b);
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2);
      ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.setLineDash([]); ctx.stroke();
      const ang = Math.atan2(y2-y1, x2-x1), al = 14, aw = .4;
      ctx.beginPath(); ctx.moveTo(x2,y2);
      ctx.lineTo(x2 - al*Math.cos(ang-aw), y2 - al*Math.sin(ang-aw));
      ctx.lineTo(x2 - al*Math.cos(ang+aw), y2 - al*Math.sin(ang+aw));
      ctx.closePath(); ctx.fillStyle = color; ctx.fill();
    }

    const at = data.apriltag;
    if (at && at.obj1_m) {
      dot(at.obj1_m,  '#22c55e', '0');
      dot(at.obj2_m,  '#22c55e', '1');
      arrow(at.obj1_m, at.obj2_m, '#22c55e');
    }
    const ma = data.model_anchored, mc = data.model_corrected, mr = data.model_raw;
    const mdl = ma || mc || mr;
    const mdlColor = ma ? '#fbbf24' : mc ? '#a78bfa' : '#60a5fa';
    if (mdl) {
      dot(mdl.obj1_m, mdlColor, '1'); dot(mdl.obj2_m, mdlColor, '2');
      arrow(mdl.obj1_m, mdl.obj2_m, mdlColor);
    }

    // Legend
    const leg = [
      at && at.obj1_m ? { color:'#22c55e', label:'AprilTag GT' } : null,
      mdl ? { color: mdlColor,
              label: ma ? 'Model (z-anchored)' : mc ? 'Model (corrected)' : 'Model (raw)' } : null,
    ].filter(Boolean);
    let lx = ox+10, ly = oy+10;
    leg.forEach(({color, label}) => {
      ctx.fillStyle='rgba(0,0,0,.55)'; ctx.fillRect(lx-4, ly-4, 154, 22);
      ctx.fillStyle=color; ctx.fillRect(lx, ly+3, 14, 14);
      ctx.fillStyle='#fff'; ctx.font='12px sans-serif';
      ctx.textAlign='left'; ctx.textBaseline='top';
      ctx.fillText(label, lx+18, ly+3);
      ly += 26;
    });
  };
  bg.src = 'data:image/png;base64,' + data.orig_b64;
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5007)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    print(f"\nAprilTag Demo Portal → http://localhost:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False)
