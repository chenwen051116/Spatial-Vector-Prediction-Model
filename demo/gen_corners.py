#!/usr/bin/env python3
"""
Use base Qwen3-VL-8B (no LoRA) to predict 4 bounding-box corners of a chosen
object in each of 10 training images.  Saves annotated images to corner_examples/.
"""
import os, sys, json, re, random
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from pathlib import Path
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import cv2
import numpy as np

PROJECT    = Path(__file__).parent
V6_ADAPTER = PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter"
OUT        = PROJECT / "corner_examples"
OUT.mkdir(exist_ok=True)

# ── load model ────────────────────────────────────────────────────────────────
print("Loading model…")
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

# ── pick 10 samples (one per unique object) ───────────────────────────────────
random.seed(7)
rows = [json.loads(l) for l in open(PROJECT / "real_dataset_v6_train.jsonl") if l.strip()]
random.shuffle(rows)
seen_objs, picks = set(), []
for r in rows:
    obj = r["object_1_name"]
    if obj in seen_objs: continue
    if not Path(r["image_rel_path"]).exists(): continue
    seen_objs.add(obj)
    picks.append(r)
    if len(picks) >= 10: break

print(f"Selected {len(picks)} samples.")

# ── prompt ────────────────────────────────────────────────────────────────────
def make_prompt(obj_name: str, W: int, H: int) -> str:
    return (
        f'Locate the "{obj_name}" in this image. '
        f'Output ONLY a JSON object with the pixel coordinates of its four '
        f'bounding-box corners (image is {W}×{H} pixels, origin top-left, x=right, y=down):\n'
        f'{{"top_left": [x, y], "top_right": [x, y], '
        f'"bottom_right": [x, y], "bottom_left": [x, y]}}'
    )

def extract_json(text: str):
    fenced = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if fenced: text = fenced.group(1)
    j0 = text.find("{"); j1 = text.rfind("}") + 1
    if j0 < 0 or j1 <= j0: return None
    try: return json.loads(text[j0:j1])
    except Exception: return None

def parse_corners(d: dict):
    keys = ["top_left", "top_right", "bottom_right", "bottom_left"]
    pts = []
    for k in keys:
        v = d.get(k)
        if not isinstance(v, list) or len(v) < 2: return None
        try: pts.append((int(round(v[0])), int(round(v[1]))))
        except: return None
    return pts

# ── run base model and annotate ───────────────────────────────────────────────
for idx, row in enumerate(picks):
    obj     = row["object_1_name"]
    img_path = Path(row["image_rel_path"])
    print(f"\n[{idx+1}/10] {obj} — {img_path.name}")

    pil = Image.open(img_path).convert("RGB")
    W, H = pil.size
    prompt = make_prompt(obj, W, H)

    messages = [{"role": "user", "content": [
        {"type": "image", "image": pil},
        {"type": "text",  "text": prompt},
    ]}]
    text   = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)
    inputs = tokenizer(text=text, images=[pil], return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    with model.disable_adapter():
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=200,
                                     do_sample=False, use_cache=True)

    response = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
    print(f"  Response: {repr(response[:300])}")

    parsed = extract_json(response)
    corners = parse_corners(parsed) if parsed else None

    # ── annotate image ────────────────────────────────────────────────────────
    img_cv = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    if corners:
        pts = np.array(corners, dtype=np.int32)
        # Draw filled quadrilateral outline
        cv2.polylines(img_cv, [pts], isClosed=True, color=(0, 200, 255), thickness=3)
        # Corner dots
        labels = ["TL", "TR", "BR", "BL"]
        colors = [(0,255,80), (80,180,255), (255,80,80), (255,200,40)]
        for i, (pt, lbl, col) in enumerate(zip(corners, labels, colors)):
            cv2.circle(img_cv, pt, 10, col, -1)
            cv2.circle(img_cv, pt, 10, (255,255,255), 2)
            cv2.putText(img_cv, lbl, (pt[0]+8, pt[1]-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        # Object label
        cx = int(np.mean([p[0] for p in corners]))
        cy = int(np.mean([p[1] for p in corners]))
        cv2.rectangle(img_cv, (cx-4, cy-20), (cx + len(obj)*11, cy+4), (0,0,0), -1)
        cv2.putText(img_cv, obj, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,220,255), 2, cv2.LINE_AA)
        print(f"  Corners: {corners}")
    else:
        # Draw red "PARSE FAIL" banner
        cv2.rectangle(img_cv, (0,0), (W, 40), (0,0,180), -1)
        cv2.putText(img_cv, f"PARSE FAIL — {obj}", (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)
        print(f"  Parse failed. raw: {repr(response[:200])}")

    out_name = f"{idx+1:02d}_{obj.replace(' ','_')}.jpg"
    cv2.imwrite(str(OUT / out_name), img_cv, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  Saved → {out_name}")

print(f"\nDone. All images in {OUT}/")
