#!/usr/bin/env python3
"""
Generic JSONL evaluator.

Works with any JSONL that has:
  - question        (str) — the prompt sent to the model
  - answer          (str) — JSON string with ground truth (must contain vector_object_1_to_2_m)
  - image_rel_path  (str) — image path relative to --image-root

Used for:
  1. Training sample sanity check  (random sample from aug train.jsonl)
  2. Pure holdout dataset eval      (e.g. TYOL, once converted)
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
from peft import PeftModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path",   type=Path, required=True,  help="Path to adapter dir")
    p.add_argument("--jsonl-path",   type=Path, required=True,  help="JSONL file to evaluate")
    p.add_argument("--image-root",   type=Path, required=True,  help="Base dir for image_rel_path")
    p.add_argument("--output-dir",   type=Path, required=True,  help="Where to write metrics JSON")
    p.add_argument("--max-samples",  type=int,  default=100,    help="Max samples to evaluate")
    p.add_argument("--random-sample", action="store_true",      help="Randomly sample rows")
    p.add_argument("--seed",         type=int,  default=42)
    p.add_argument("--load-in-4bit", action="store_true", default=True)
    p.add_argument("--label",        type=str,  default="eval", help="Label for output file name")
    return p.parse_args()


def load_rows(jsonl_path: Path, max_samples: int, random_sample: bool, seed: int) -> list[dict]:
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


def extract_vector(text: str) -> list[float] | None:
    # Try all JSON objects, prefer the last valid one (handles CoT responses)
    matches = list(re.finditer(r'\{[^{}]*\}', text, re.DOTALL))
    for m in reversed(matches):
        try:
            d = json.loads(m.group())
            v = d.get("vector_object_1_to_2_m")
            if isinstance(v, list) and len(v) == 3:
                return [float(x) for x in v]
        except Exception:
            pass
    return None


def l2(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def resolve_image_path(image_root: Path, rel_path: str, dataset_name: str = "") -> Path | None:
    """Try multiple image roots to find the actual image file."""
    candidates = [
        image_root / rel_path,
        image_root / "output_bop_valid_3000plus" / rel_path,
        image_root / "ood_nocs_real275_strict_test_500" / rel_path,
        image_root / "ood_housecat6d_test_500" / rel_path,
    ]
    # Try converted_datasets/<dataset_name>/<rel_path>
    if dataset_name:
        candidates.append(image_root / "converted_datasets" / dataset_name / rel_path)
    # Also try any converted_datasets subdirectory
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
    if not rows:
        print(f"ERROR: no rows loaded from {args.jsonl_path}")
        return 1

    print(f"Evaluating {len(rows)} samples from {args.jsonl_path.name}")
    print(f"Image root: {args.image_root}")

    # Load model
    base_model_name = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=base_model_name,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing=False,
    )
    model = PeftModel.from_pretrained(model, str(args.model_path))
    FastVisionModel.for_inference(model)
    model.eval()

    errors = []
    parse_failures = 0

    for i, row in enumerate(rows):
        img_path = resolve_image_path(
            args.image_root,
            row["image_rel_path"],
            row.get("dataset_name", ""),
        )
        if img_path is None:
            print(f"  [{i+1}/{len(rows)}] Image not found: {row['image_rel_path']} — skipping")
            parse_failures += 1
            continue

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  [{i+1}/{len(rows)}] Image load error: {e} — skipping")
            parse_failures += 1
            continue

        question = row["question"]
        messages = [{
            "role": "user",
            "content": [
                {"type": "text",  "text": question},
                {"type": "image", "image": image},
            ],
        }]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text=[text], images=[image], return_tensors="pt").to("cuda")

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Parse ground truth
        gt_answer = row.get("answer", "")
        if isinstance(gt_answer, str):
            gt = extract_vector(gt_answer)
        else:
            gt = row.get("target_vector_object_1_to_2_m")

        pred = extract_vector(response)

        if gt is None or pred is None:
            parse_failures += 1
            if i < 5:
                print(f"  [{i+1}] Parse fail — gt={gt is not None} pred={pred is not None}")
            continue

        err = l2(pred, gt)
        errors.append(err)

        if (i + 1) % 10 == 0:
            mean_so_far = np.mean(errors) if errors else float("nan")
            print(f"  [{i+1}/{len(rows)}] running mean L2: {mean_so_far*100:.2f} cm")

    # Metrics
    total = len(rows)
    parsed = len(errors)
    metrics = {
        "label":             args.label,
        "jsonl_path":        str(args.jsonl_path),
        "total_samples":     total,
        "parsed_samples":    parsed,
        "parse_failures":    parse_failures,
        "parse_success_rate": parsed / total if total > 0 else 0.0,
        "vector_l2_error_mean":   float(np.mean(errors))   if errors else None,
        "vector_l2_error_median": float(np.median(errors)) if errors else None,
        "vector_l2_error_std":    float(np.std(errors))    if errors else None,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
