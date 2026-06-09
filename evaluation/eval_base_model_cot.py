#!/usr/bin/env python3
"""
Evaluate the BASE Qwen3-VL model (no fine-tuning) with CoT questions.
Uses a lenient vector extractor that tries multiple key names and
falls back to raw regex scanning for 3-float arrays.
"""
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from unsloth import FastVisionModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl-path",  type=Path, required=True)
    p.add_argument("--image-root",  type=Path, required=True)
    p.add_argument("--output-dir",  type=Path, required=True)
    p.add_argument("--max-samples", type=int,  default=200)
    p.add_argument("--random-sample", action="store_true")
    p.add_argument("--seed",        type=int,  default=42)
    p.add_argument("--label",       type=str,  default="base_cot")
    p.add_argument("--max-new-tokens", type=int, default=512)
    return p.parse_args()


def load_rows(jsonl_path, max_samples, random_sample, seed):
    rows = []
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if random_sample and len(rows) > max_samples:
        random.seed(seed)
        rows = random.sample(rows, max_samples)
    else:
        rows = rows[:max_samples]
    return rows


# ── lenient vector extractor ──────────────────────────────────────────────────
VECTOR_KEYS = [
    "vector_object_1_to_2_m",
    "vector",
    "spatial_vector",
    "translation_vector",
    "displacement_vector",
    "relative_vector",
    "vector_m",
    "vec",
]

def extract_vector(text: str) -> list[float] | None:
    # 1. Try all JSON objects — check multiple key names, prefer last match
    matches = list(re.finditer(r'\{[^{}]*\}', text, re.DOTALL))
    for m in reversed(matches):
        try:
            d = json.loads(m.group())
            for key in VECTOR_KEYS:
                v = d.get(key)
                if isinstance(v, list) and len(v) == 3:
                    return [float(x) for x in v]
        except Exception:
            pass

    # 2. Fallback: scan for last occurrence of a 3-float array near "vector" keyword
    # Pattern: [±float, ±float, ±float]
    array_pat = re.compile(
        r'\[\s*(-?\d+\.?\d*(?:e[+-]?\d+)?)\s*,\s*(-?\d+\.?\d*(?:e[+-]?\d+)?)\s*,\s*(-?\d+\.?\d*(?:e[+-]?\d+)?)\s*\]'
    )
    # Find all 3-float arrays, pick the last one that's near "vector" context
    all_arrays = list(array_pat.finditer(text))
    for m in reversed(all_arrays):
        context = text[max(0, m.start()-200):m.end()+50].lower()
        if any(kw in context for kw in ["vector", "spatial", "displacement", "from", "to"]):
            try:
                return [float(m.group(1)), float(m.group(2)), float(m.group(3))]
            except Exception:
                pass

    # 3. Last resort: just take the last 3-float array in the response
    if all_arrays:
        m = all_arrays[-1]
        try:
            return [float(m.group(1)), float(m.group(2)), float(m.group(3))]
        except Exception:
            pass

    return None


def l2(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def resolve_image_path(image_root, rel_path, dataset_name=""):
    candidates = [image_root / rel_path]
    converted = image_root / "converted_datasets"
    if converted.is_dir():
        for sub in converted.iterdir():
            if sub.is_dir():
                candidates.append(sub / rel_path)
    for p in candidates:
        if p.exists():
            return p
    return None


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.jsonl_path, args.max_samples, args.random_sample, args.seed)
    print(f"Evaluating {len(rows)} samples — BASE model (no fine-tuning)")
    print(f"Image root: {args.image_root}")

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True,
        use_gradient_checkpointing=False,
    )
    FastVisionModel.for_inference(model)
    model.eval()

    errors = []
    parse_failures = 0
    raw_outputs = []   # save a few for inspection

    for i, row in enumerate(rows):
        img_path = resolve_image_path(
            args.image_root, row["image_rel_path"], row.get("dataset_name", "")
        )
        if img_path is None:
            parse_failures += 1
            continue
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            parse_failures += 1
            continue

        messages = [{
            "role": "user",
            "content": [
                {"type": "text",  "text": row["question"]},
                {"type": "image", "image": image},
            ],
        }]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text=[text], images=[image], return_tensors="pt").to("cuda")

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        response = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        # save first 5 raw outputs for inspection
        if len(raw_outputs) < 5:
            raw_outputs.append({
                "sample_id": row.get("id", i),
                "question": row["question"][:300],
                "response": response,
                "gt_answer": row.get("answer", "")[:300],
            })

        gt_answer = row.get("answer", "")
        gt = extract_vector(gt_answer if isinstance(gt_answer, str) else "")
        if gt is None:
            gt_vec = row.get("target_vector_object_1_to_2_m")
            if gt_vec:
                gt = [float(x) for x in gt_vec]

        pred = extract_vector(response)

        if gt is None or pred is None:
            parse_failures += 1
            if i < 5:
                print(f"  [{i+1}] Parse fail — gt={gt is not None} pred={pred is not None}")
                if pred is None:
                    print(f"    Response snippet: {response[:200]}")
            continue

        err = l2(pred, gt)
        errors.append(err)

        if (i + 1) % 10 == 0:
            mean_so_far = np.mean(errors) if errors else float("nan")
            print(f"  [{i+1}/{len(rows)}] running mean L2: {mean_so_far*100:.2f} cm")

    total = len(rows)
    parsed = len(errors)
    metrics = {
        "label":              args.label,
        "model":              "base (no fine-tuning)",
        "jsonl_path":         str(args.jsonl_path),
        "total_samples":      total,
        "parsed_samples":     parsed,
        "parse_failures":     parse_failures,
        "parse_success_rate": parsed / total if total > 0 else 0.0,
        "vector_l2_error_mean":   float(np.mean(errors))        if errors else None,
        "vector_l2_error_median": float(np.median(errors))      if errors else None,
        "vector_l2_error_std":    float(np.std(errors))         if errors else None,
        "vector_l2_error_p90":    float(np.percentile(errors, 90)) if errors else None,
    }

    print("\n=== Results ===")
    print(f"  Samples:    {parsed}/{total}")
    if errors:
        print(f"  Mean L2:    {metrics['vector_l2_error_mean']*100:.2f} cm")
        print(f"  Median L2:  {metrics['vector_l2_error_median']*100:.2f} cm")
        print(f"  P90 L2:     {metrics['vector_l2_error_p90']*100:.2f} cm")

    out_file = args.output_dir / f"{args.label}_metrics.json"
    out_file.write_text(json.dumps(metrics, indent=2))
    print(f"  Saved: {out_file}")

    raw_file = args.output_dir / f"{args.label}_raw_outputs.json"
    raw_file.write_text(json.dumps(raw_outputs, indent=2))
    print(f"  Raw outputs: {raw_file}")


if __name__ == "__main__":
    main()
