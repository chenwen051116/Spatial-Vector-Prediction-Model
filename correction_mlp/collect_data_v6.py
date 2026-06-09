#!/usr/bin/env python3
"""
Collect (hidden_states, gt_values, pred_values) triples from the v6 fine-tuned model.

Same approach as collect_data.py but:
  - Uses the v6 adapter by default
  - Also saves pred_values so training can compute actual L2 error as confidence target
  - Uses real_dataset_v6_train.jsonl

Usage:
    python correction_mlp/collect_data_v6.py --max-samples 10000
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
    find_number_char_spans,
    char_spans_to_token_indices,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter",     type=Path,
                   default=PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter")
    p.add_argument("--jsonl",       type=Path,
                   default=PROJECT / "real_dataset_v6_train.jsonl")
    p.add_argument("--image-root",  type=Path, default=PROJECT)
    p.add_argument("--output",      type=Path,
                   default=PROJECT / "correction_mlp/data/v6_hidden_states.pt")
    p.add_argument("--max-samples", type=int,  default=10000)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed",        type=int,  default=42)
    return p.parse_args()


def resolve_image(image_root: Path, rel_path: str) -> Path | None:
    for candidate in [image_root / rel_path, PROJECT / rel_path]:
        if candidate.exists():
            return candidate
    return None


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    # ── load model ────────────────────────────────────────────────────────────
    print("Loading v6 model...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True,
        use_gradient_checkpointing=False,
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    FastVisionModel.for_inference(model)
    model.eval()
    print(f"  Adapter: {args.adapter}")

    # ── load rows ─────────────────────────────────────────────────────────────
    rows = [json.loads(l) for l in args.jsonl.open() if l.strip()]
    if len(rows) > args.max_samples:
        rows = random.sample(rows, args.max_samples)
    print(f"Processing {len(rows)} samples from {args.jsonl.name}...")

    all_hidden_states = []
    all_gt_values     = []
    all_pred_values   = []   # ← new: raw model predictions for confidence target
    skipped = 0

    for i, row in enumerate(rows):
        img_path = resolve_image(args.image_root, row["image_rel_path"])
        if img_path is None:
            skipped += 1; continue
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            skipped += 1; continue

        gt_vals = get_gt_values(row)
        if gt_vals is None:
            skipped += 1; continue

        messages = [{"role": "user", "content": [
            {"type": "text",  "text": row["question"]},
            {"type": "image", "image": image},
        ]}]
        text_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text=[text_prompt], images=[image], return_tensors="pt").to("cuda")
        prompt_len = inputs["input_ids"].shape[1]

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

        new_token_ids  = gen_ids[0][prompt_len:]
        response_text  = tokenizer.decode(new_token_ids, skip_special_tokens=True)

        pred_json, json_start, _ = extract_json_block(response_text)
        if pred_json is None:
            skipped += 1; continue
        pred_vals = get_10_values_from_json(pred_json)
        if pred_vals is None:
            skipped += 1; continue

        resp_enc = tokenizer(
            text=response_text, return_offsets_mapping=True,
            return_tensors="pt", add_special_tokens=False,
        )
        offsets = resp_enc["offset_mapping"][0]

        char_spans = find_number_char_spans(response_text, json_start, pred_vals)
        if char_spans is None:
            skipped += 1; continue

        token_groups = char_spans_to_token_indices(char_spans, offsets, 0)
        if any(len(g) == 0 for g in token_groups):
            skipped += 1; continue

        if not captured_hs:
            skipped += 1; continue
        gen_hs_t = torch.cat(captured_hs, dim=0)  # (gen_len, 4096)

        group_vecs = []
        for group in token_groups:
            group_t = torch.tensor(group, dtype=torch.long)
            group_t = group_t[group_t < gen_hs_t.shape[0]]
            if len(group_t) == 0:
                break
            group_vecs.append(gen_hs_t[group_t].mean(0))

        if len(group_vecs) != 10:
            skipped += 1; continue

        all_hidden_states.append(torch.stack(group_vecs, dim=0))          # (10, 4096)
        all_gt_values.append(torch.tensor(gt_vals,   dtype=torch.float32))  # (10,)
        all_pred_values.append(torch.tensor(pred_vals, dtype=torch.float32)) # (10,)

        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(rows)}] collected={len(all_hidden_states)} skipped={skipped}")

        if len(all_hidden_states) >= args.max_samples:
            print(f"  Reached {args.max_samples}. Stopping.")
            break

    if not all_hidden_states:
        print("ERROR: no samples collected"); return 1

    dataset = {
        "hidden_states": torch.stack(all_hidden_states, dim=0),  # (N, 10, 4096)
        "gt_values":     torch.stack(all_gt_values,     dim=0),  # (N, 10)
        "pred_values":   torch.stack(all_pred_values,   dim=0),  # (N, 10)
    }
    torch.save(dataset, args.output)
    print(f"\nSaved {len(all_hidden_states)} samples → {args.output}")
    print(f"Skipped: {skipped}")
    print(f"hidden_states : {dataset['hidden_states'].shape}")
    print(f"gt_values     : {dataset['gt_values'].shape}")
    print(f"pred_values   : {dataset['pred_values'].shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
