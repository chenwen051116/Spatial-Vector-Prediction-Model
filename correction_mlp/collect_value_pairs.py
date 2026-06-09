#!/usr/bin/env python3
"""
Collect (pred_values_10, gt_values_10) pairs from the v5 fine-tuned model.
Much lighter than collect_data.py — no hidden state extraction.

Usage:
    python correction_mlp/collect_value_pairs.py --max-samples 2000
"""
from __future__ import annotations
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))
from correction_mlp.collect_data import (
    extract_json_block,
    get_10_values_from_json,
    get_gt_values,
    resolve_image,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter",     type=Path,
                   default=PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v5/adapter")
    p.add_argument("--jsonl",       type=Path,
                   default=PROJECT / "qwen3_vl_spatial/data_v5/train.jsonl")
    p.add_argument("--image-root",  type=Path, default=PROJECT)
    p.add_argument("--output",      type=Path,
                   default=PROJECT / "correction_mlp/data/value_pairs.pt")
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print("Loading fine-tuned model...", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True,
        use_gradient_checkpointing=False,
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    FastVisionModel.for_inference(model)
    model.eval()

    import random as _random
    _random.seed(args.seed)
    rows = []
    with args.jsonl.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if len(rows) > args.max_samples:
        rows = _random.sample(rows, args.max_samples)
    print(f"Processing {len(rows)} samples...", flush=True)

    all_pred = []
    all_gt   = []
    skipped  = 0

    for i, row in enumerate(rows):
        img_path = resolve_image(args.image_root, row["image_rel_path"])
        if img_path is None:
            skipped += 1
            continue
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            skipped += 1
            continue

        gt_vals = get_gt_values(row)
        if gt_vals is None:
            skipped += 1
            continue

        messages = [{
            "role": "user",
            "content": [
                {"type": "text",  "text": row["question"]},
                {"type": "image", "image": image},
            ],
        }]
        text_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text=[text_prompt], images=[image], return_tensors="pt").to("cuda")
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)

        response_text = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)

        pred_json, _, _ = extract_json_block(response_text)
        if pred_json is None:
            skipped += 1
            continue
        pred_vals = get_10_values_from_json(pred_json)
        if pred_vals is None:
            skipped += 1
            continue

        all_pred.append(torch.tensor(pred_vals, dtype=torch.float32))
        all_gt.append(torch.tensor(gt_vals,   dtype=torch.float32))

        if len(all_pred) >= args.max_samples:
            print(f"  Reached {args.max_samples} samples. Stopping early.", flush=True)
            break

        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(rows)}] collected={len(all_pred)} skipped={skipped}", flush=True)

    if not all_pred:
        print("ERROR: No samples collected!")
        return 1

    dataset = {
        "pred_values": torch.stack(all_pred, dim=0),  # (N, 10)
        "gt_values":   torch.stack(all_gt,   dim=0),  # (N, 10)
    }
    torch.save(dataset, args.output)
    print(f"\nSaved {len(all_pred)} samples → {args.output}", flush=True)
    print(f"Skipped: {skipped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
