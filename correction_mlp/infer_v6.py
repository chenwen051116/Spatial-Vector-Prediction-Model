#!/usr/bin/env python3
"""
Inference pipeline: v6 model + CorrectionMLPWithConfidence.

Outputs:
  - CoT reasoning text
  - Corrected 10 numeric values
  - Confidence score [0.0 – 1.0] and expected error in cm

Usage:
    python correction_mlp/infer_v6.py \
        --image path/to/image.png \
        --question "Camera intrinsics: fx=... What is the spatial vector from X to Y?"
"""
from __future__ import annotations
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))

from correction_mlp.model import CorrectionMLPWithConfidence
from correction_mlp.collect_data import (
    extract_json_block,
    get_10_values_from_json,
    find_number_char_spans,
    char_spans_to_token_indices,
)

CONF_SCALE = 0.05   # 5 cm → confidence ≈ 0.37;  1 cm → 0.82;  10 cm → 0.14


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter",    type=Path,
                   default=PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter")
    p.add_argument("--mlp-dir",    type=Path,
                   default=PROJECT / "correction_mlp/checkpoints_v6")
    p.add_argument("--image",      type=Path, required=True)
    p.add_argument("--question",   type=str,  required=True)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--conf-scale", type=float, default=CONF_SCALE,
                   help="Scale for confidence = exp(-error/scale). Default 0.05 m.")
    return p.parse_args()


def load_model(adapter: Path):
    print("Loading v6 model...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True,
        use_gradient_checkpointing=False,
    )
    model = PeftModel.from_pretrained(model, str(adapter))
    FastVisionModel.for_inference(model)
    model.eval()
    return model, tokenizer


def load_mlp(mlp_dir: Path):
    print("Loading CorrectionMLPWithConfidence...")
    norm = json.load(open(mlp_dir / "norm_stats.json"))
    mean = torch.tensor(norm["mean"], dtype=torch.float32)
    std  = torch.tensor(norm["std"],  dtype=torch.float32)
    mlp  = CorrectionMLPWithConfidence()
    mlp.load_state_dict(torch.load(mlp_dir / "best.pt", map_location="cpu"))
    mlp.eval()
    return mlp, mean, std


def run(args):
    model, tokenizer = load_model(args.adapter)
    mlp, norm_mean, norm_std = load_mlp(args.mlp_dir)

    image = Image.open(args.image).convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "text",  "text": args.question},
        {"type": "image", "image": image},
    ]}]
    text_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs    = tokenizer(text=[text_prompt], images=[image], return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    # generate + capture hidden states
    captured_hs = []
    def _hook(module, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if hs is not None:
            captured_hs.append(hs[:, -1, :].detach().cpu().float())

    handle = model.base_model.model.language_model.layers[-1].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
            )
    finally:
        handle.remove()

    new_ids       = gen_ids[0][prompt_len:]
    response_text = tokenizer.decode(new_ids, skip_special_tokens=True)

    pred_json, json_start, json_end = extract_json_block(response_text)
    if pred_json is None:
        print("\n[No JSON found in response]\n"); print(response_text); return

    pred_vals = get_10_values_from_json(pred_json)
    if pred_vals is None:
        print("\n[Could not extract 10 values]\n"); print(response_text); return

    resp_enc     = tokenizer(text=response_text, return_offsets_mapping=True,
                             return_tensors="pt", add_special_tokens=False)
    offsets      = resp_enc["offset_mapping"][0]
    char_spans   = find_number_char_spans(response_text, json_start, pred_vals)
    token_groups = char_spans_to_token_indices(char_spans, offsets, 0) if char_spans else None

    if not captured_hs or token_groups is None or any(len(g)==0 for g in token_groups):
        print("\n[Hidden state extraction failed — returning raw prediction]\n")
        print(response_text); return

    gen_hs_t = torch.cat(captured_hs, dim=0)
    group_vecs = []
    for group in token_groups:
        gt = torch.tensor(group, dtype=torch.long)
        gt = gt[gt < gen_hs_t.shape[0]]
        if len(gt) == 0: break
        group_vecs.append(gen_hs_t[gt].mean(0))

    if len(group_vecs) != 10:
        print("\n[Hidden state alignment failed — returning raw prediction]\n")
        print(response_text); return

    hs = torch.stack(group_vecs, dim=0).unsqueeze(0)  # (1, 10, 4096)

    with torch.no_grad():
        corr_norm, log_err = mlp(hs)

    corrected_vals = (corr_norm[0] * norm_std + norm_mean).tolist()
    expected_err_m = torch.exp(log_err[0, 0]).item() - 1e-4   # undo log(x + 1e-4)
    expected_err_m = max(expected_err_m, 0.0)
    confidence     = CorrectionMLPWithConfidence.confidence_score(
        torch.tensor(expected_err_m), scale=args.conf_scale
    ).item()

    # rebuild corrected JSON
    try:
        d = json.loads(response_text[json_start:json_end])
        fields = [
            ("object_1_translation_m", [0,1,2]),
            ("object_2_translation_m", [3,4,5]),
            ("vector_object_1_to_2_m", [6,7,8]),
        ]
        for key, indices in fields:
            d[key] = [round(corrected_vals[i], 5) for i in indices]
        d["distance_m"] = round(corrected_vals[9], 5)
        corrected_json  = json.dumps(d)
        corrected_text  = response_text[:json_start] + corrected_json + response_text[json_end:]
    except Exception:
        corrected_text = response_text

    labels = ["obj1_x","obj1_y","obj1_z","obj2_x","obj2_y","obj2_z",
              "vec_x", "vec_y", "vec_z", "dist"]

    print("\n" + "="*60)
    print("RESPONSE (MLP-corrected values):")
    print("="*60)
    print(corrected_text)
    print("\n" + "="*60)
    print(f"CONFIDENCE : {confidence:.3f}   (expected error ≈ {expected_err_m*100:.1f} cm)")
    print("="*60)
    print(f"{'Field':<10}  {'Raw':>10}  {'Corrected':>10}  {'Δ':>10}")
    print("-"*46)
    for lbl, orig, corr in zip(labels, pred_vals, corrected_vals):
        print(f"{lbl:<10}  {orig:+10.5f}  {corr:+10.5f}  {corr-orig:+10.5f}")


if __name__ == "__main__":
    run(parse_args())
