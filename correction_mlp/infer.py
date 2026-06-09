#!/usr/bin/env python3
"""
Inference pipeline: fine-tuned model + CorrectionMLP.
Generates CoT response, corrects the 10 numeric values, prints full result.
"""
from __future__ import annotations
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))
from correction_mlp.model import CorrectionMLP
from correction_mlp.collect_data import (
    extract_json_block,
    get_10_values_from_json,
    find_number_char_spans,
    char_spans_to_token_indices,
    NUMERIC_FIELDS,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter",    type=Path,
                   default=PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v5/adapter")
    p.add_argument("--mlp-dir",   type=Path,
                   default=PROJECT / "correction_mlp/checkpoints")
    p.add_argument("--image",     type=Path, required=True)
    p.add_argument("--question",  type=str,  required=True)
    p.add_argument("--max-new-tokens", type=int, default=512)
    return p.parse_args()


def load_norm_stats(mlp_dir: Path):
    with open(mlp_dir / "norm_stats.json") as f:
        d = json.load(f)
    mean = torch.tensor(d["mean"], dtype=torch.float32)
    std  = torch.tensor(d["std"],  dtype=torch.float32)
    return mean, std


def substitute_values_in_text(text: str, json_start: int, json_end: int,
                                old_vals: list[float], new_vals: list[float]) -> str:
    """Replace the JSON block in text with one containing corrected values."""
    old_json_str = text[json_start:json_end]
    try:
        d = json.loads(old_json_str)
    except Exception:
        return text  # fallback: return unchanged

    # Update in-place
    for (field, idx), new_v in zip(NUMERIC_FIELDS, new_vals):
        if idx is None:
            d[field] = round(float(new_v), 5)
        else:
            arr = list(d[field])
            arr[idx] = round(float(new_v), 5)
            d[field] = arr

    new_json_str = json.dumps(d)
    return text[:json_start] + new_json_str + text[json_end:]


def run(args):
    print("Loading fine-tuned model...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True,
        use_gradient_checkpointing=False,
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    FastVisionModel.for_inference(model)
    model.eval()

    print("Loading CorrectionMLP...")
    norm_mean, norm_std = load_norm_stats(args.mlp_dir)
    mlp = CorrectionMLP()
    mlp.load_state_dict(torch.load(args.mlp_dir / "best.pt", map_location="cpu"))
    mlp.eval()

    # ── prepare input ─────────────────────────────────────────────────────────
    image = Image.open(args.image).convert("RGB")
    messages = [{
        "role": "user",
        "content": [
            {"type": "text",  "text": args.question},
            {"type": "image", "image": image},
        ],
    }]
    text_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text=[text_prompt], images=[image], return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    # ── generate + capture hidden states via hook ─────────────────────────────
    print("Generating response...")
    captured_hs = []
    def _hook(module, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if hs is not None:
            captured_hs.append(hs[:, -1, :].detach().cpu().float())

    last_layer = model.base_model.model.language_model.layers[-1]
    handle = last_layer.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    finally:
        handle.remove()

    new_token_ids = gen_ids[0][prompt_len:]
    response_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)

    # ── parse JSON ────────────────────────────────────────────────────────────
    pred_json, json_start, json_end = extract_json_block(response_text)
    if pred_json is None:
        print("\n[No JSON found in response — returning raw output]\n")
        print(response_text)
        return

    pred_vals = get_10_values_from_json(pred_json)
    if pred_vals is None:
        print("\n[Could not extract 10 values — returning raw output]\n")
        print(response_text)
        return

    # ── hidden states ─────────────────────────────────────────────────────────
    resp_enc = tokenizer(
        text=response_text,
        return_offsets_mapping=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    offsets  = resp_enc["offset_mapping"][0]

    char_spans = find_number_char_spans(response_text, json_start, pred_vals)
    if char_spans is None:
        print("\n[Could not locate token positions — returning raw output]\n")
        print(response_text)
        return

    token_groups = char_spans_to_token_indices(char_spans, offsets, 0)

    if not captured_hs:
        print("\n[Hidden states unavailable — returning raw output]\n")
        print(response_text)
        return

    gen_hs_t = torch.cat(captured_hs, dim=0)  # (gen_len, 4096)

    group_vecs = []
    for group in token_groups:
        group_t = torch.tensor(group, dtype=torch.long)
        group_t = group_t[group_t < gen_hs_t.shape[0]]
        if len(group_t) == 0:
            break
        group_vecs.append(gen_hs_t[group_t].mean(0))

    if len(group_vecs) != 10:
        print("\n[Hidden state extraction failed — returning raw output]\n")
        print(response_text)
        return

    hs = torch.stack(group_vecs, dim=0).unsqueeze(0)  # (1, 10, 4096)

    # ── MLP correction ────────────────────────────────────────────────────────
    with torch.no_grad():
        corrected_norm = mlp(hs)[0]  # (10,)
    corrected = corrected_norm * norm_std + norm_mean
    corrected_vals = corrected.tolist()

    # ── substitute and print ──────────────────────────────────────────────────
    corrected_text = substitute_values_in_text(
        response_text, json_start, json_end, pred_vals, corrected_vals
    )

    print("\n" + "="*60)
    print("FULL OUTPUT (text + MLP-corrected values):")
    print("="*60)
    print(corrected_text)
    print("\n" + "="*60)
    print("Original predicted values:")
    labels = ["obj1_x","obj1_y","obj1_z","obj2_x","obj2_y","obj2_z","vec_x","vec_y","vec_z","dist"]
    for lbl, orig, corr in zip(labels, pred_vals, corrected_vals):
        print(f"  {lbl:8s}: {orig:+.5f}  →  {corr:+.5f}  (Δ={corr-orig:+.5f})")


if __name__ == "__main__":
    run(parse_args())
