#!/usr/bin/env python3
"""
Collect (hidden_states_10, gt_values_10) pairs from the v5 fine-tuned model.
Runs inference on training data, extracts last-layer hidden states at the
token positions of each of the 10 predicted numeric values, and saves to disk.

Usage:
    python correction_mlp/collect_data.py --max-samples 10000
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


# ── JSON key order for the 10 values ─────────────────────────────────────────
# Matches the order they appear in the CoT JSON output
NUMERIC_FIELDS = [
    ("object_1_translation_m", 0),
    ("object_1_translation_m", 1),
    ("object_1_translation_m", 2),
    ("object_2_translation_m", 0),
    ("object_2_translation_m", 1),
    ("object_2_translation_m", 2),
    ("vector_object_1_to_2_m", 0),
    ("vector_object_1_to_2_m", 1),
    ("vector_object_1_to_2_m", 2),
    ("distance_m", None),
]

GT_FIELDS = [
    ("target_object_1_translation_m", 0),
    ("target_object_1_translation_m", 1),
    ("target_object_1_translation_m", 2),
    ("target_object_2_translation_m", 0),
    ("target_object_2_translation_m", 1),
    ("target_object_2_translation_m", 2),
    ("target_vector_object_1_to_2_m", 0),
    ("target_vector_object_1_to_2_m", 1),
    ("target_vector_object_1_to_2_m", 2),
    ("target_distance_m", None),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter",     type=Path,
                   default=PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v5/adapter")
    p.add_argument("--jsonl",       type=Path,
                   default=PROJECT / "qwen3_vl_spatial/data_v5/train.jsonl")
    p.add_argument("--image-root",  type=Path, default=PROJECT)
    p.add_argument("--output",      type=Path,
                   default=PROJECT / "correction_mlp/data/train_hidden_states.pt")
    p.add_argument("--max-samples", type=int, default=10000)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def resolve_image(image_root: Path, rel_path: str) -> Path | None:
    candidates = [
        image_root / rel_path,
        PROJECT / rel_path,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def extract_json_block(text: str) -> dict | None:
    """Find the last {...} JSON object in text."""
    matches = list(re.finditer(r'\{[^{}]*\}', text, re.DOTALL))
    for m in reversed(matches):
        try:
            d = json.loads(m.group())
            if "object_1_translation_m" in d or "vector_object_1_to_2_m" in d:
                return d, m.start(), m.end()
        except Exception:
            pass
    return None, -1, -1


def get_10_values_from_json(d: dict) -> list[float] | None:
    """Extract 10 floats from parsed JSON dict in fixed order."""
    try:
        vals = []
        for field, idx in NUMERIC_FIELDS:
            v = d[field]
            vals.append(float(v[idx] if idx is not None else v))
        return vals
    except Exception:
        return None


def get_gt_values(row: dict) -> list[float] | None:
    """Extract 10 GT floats from JSONL row."""
    try:
        vals = []
        for field, idx in GT_FIELDS:
            v = row[field]
            vals.append(float(v[idx] if idx is not None else v))
        return vals
    except Exception:
        # fallback: parse from answer field
        answer = row.get("answer", "")
        d, _, _ = extract_json_block(answer)
        if d is None:
            return None
        return get_10_values_from_json(d)


def find_number_char_spans(text: str, json_start: int, pred_values: list[float]) -> list[tuple[int,int]] | None:
    """
    For each of the 10 predicted values, find its character span in `text`.
    We scan the JSON block for each number in order of appearance.
    Returns list of (start, end) char positions, or None if any not found.
    """
    spans = []
    # Pattern: optional minus, digits, optional decimal part
    num_pat = re.compile(r'-?\d+\.?\d*(?:e[+-]?\d+)?')
    # Collect all number matches within the JSON block
    json_text = text[json_start:]
    all_nums = [(m.start() + json_start, m.end() + json_start, float(m.group()))
                for m in num_pat.finditer(json_text)]

    # For each of the 10 predicted values, find the closest match in order
    cursor = 0
    for val in pred_values:
        found = False
        for i in range(cursor, len(all_nums)):
            start, end, num = all_nums[i]
            if abs(num - val) < 1e-4:
                spans.append((start, end))
                cursor = i + 1
                found = True
                break
        if not found:
            return None
    return spans


def char_spans_to_token_indices(char_spans: list[tuple[int,int]], offsets: torch.Tensor, prompt_len_chars: int) -> list[list[int]]:
    """
    Map character spans in the full decoded text to token indices.
    offsets: (seq_len, 2) — character start/end per token
    """
    token_groups = []
    for char_start, char_end in char_spans:
        group = []
        for tok_idx, (ts, te) in enumerate(offsets.tolist()):
            # token overlaps with char span
            if te > char_start and ts < char_end:
                group.append(tok_idx)
        token_groups.append(group)
    return token_groups


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # ── load model ────────────────────────────────────────────────────────────
    print("Loading fine-tuned model...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True,
        use_gradient_checkpointing=False,
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    FastVisionModel.for_inference(model)
    model.eval()

    # ── load rows ─────────────────────────────────────────────────────────────
    import random
    random.seed(args.seed)
    rows = []
    with args.jsonl.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if len(rows) > args.max_samples:
        rows = random.sample(rows, args.max_samples)
    print(f"Processing {len(rows)} samples...")

    all_hidden_states = []
    all_gt_values = []
    skipped = 0

    for i, row in enumerate(rows):
        # ── image ──────────────────────────────────────────────────────────
        img_path = resolve_image(args.image_root, row["image_rel_path"])
        if img_path is None:
            skipped += 1
            continue
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            skipped += 1
            continue

        # ── GT values ──────────────────────────────────────────────────────
        gt_vals = get_gt_values(row)
        if gt_vals is None:
            skipped += 1
            continue

        # ── generate ───────────────────────────────────────────────────────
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

        # ── generate + capture hidden states via hook ───────────────────────
        # Register a hook on the last decoder layer.
        # Unsloth calls it once per generated token: captured[t] = t-th token hs.
        captured_hs = []
        def _hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if hs is not None:
                captured_hs.append(hs[:, -1, :].detach().cpu().float())  # (1, hidden)

        last_layer = model.base_model.model.language_model.layers[-1]
        handle = last_layer.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
        finally:
            handle.remove()

        new_token_ids = gen_ids[0][prompt_len:]
        response_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)

        # ── parse JSON from response ────────────────────────────────────────
        pred_json, json_start_in_resp, _ = extract_json_block(response_text)
        if pred_json is None:
            skipped += 1
            continue
        pred_vals = get_10_values_from_json(pred_json)
        if pred_vals is None:
            skipped += 1
            continue

        # ── decode full text for offset mapping ────────────────────────────
        resp_enc = tokenizer(
            text=response_text,
            return_offsets_mapping=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        offsets = resp_enc["offset_mapping"][0]  # (resp_len, 2)

        # ── find char spans of the 10 numbers in response text ─────────────
        char_spans = find_number_char_spans(response_text, json_start_in_resp, pred_vals)
        if char_spans is None:
            skipped += 1
            continue

        token_groups = char_spans_to_token_indices(char_spans, offsets, 0)
        if any(len(g) == 0 for g in token_groups):
            skipped += 1
            continue

        # ── build per-token hidden state tensor ─────────────────────────────
        # captured_hs[t] = last-layer hs of the t-th generated token, shape (1, 4096)
        gen_len = len(captured_hs)
        if gen_len == 0:
            skipped += 1
            continue
        gen_hs_t = torch.cat(captured_hs, dim=0)  # (gen_len, 4096)

        # mean-pool per value group (token_groups 0-indexed into re-encoded response)
        group_vecs = []
        for group in token_groups:
            group_t = torch.tensor(group, dtype=torch.long)
            group_t = group_t[group_t < gen_hs_t.shape[0]]
            if len(group_t) == 0:
                break
            vec = gen_hs_t[group_t].mean(0)  # (hidden_dim,)
            group_vecs.append(vec)

        if len(group_vecs) != 10:
            skipped += 1
            continue

        hs = torch.stack(group_vecs, dim=0)  # (10, 4096)
        gt = torch.tensor(gt_vals, dtype=torch.float32)  # (10,)

        all_hidden_states.append(hs)
        all_gt_values.append(gt)

        if (i + 1) % 100 == 0:
            collected = len(all_hidden_states)
            print(f"  [{i+1}/{len(rows)}] collected={collected} skipped={skipped}")

        if len(all_hidden_states) >= args.max_samples:
            print(f"  Reached {args.max_samples} collected samples. Stopping early.")
            break

    if not all_hidden_states:
        print("ERROR: No samples collected!")
        return 1

    dataset = {
        "hidden_states": torch.stack(all_hidden_states, dim=0),  # (N, 10, 4096)
        "gt_values":     torch.stack(all_gt_values,     dim=0),  # (N, 10)
    }
    torch.save(dataset, args.output)
    print(f"\nSaved {len(all_hidden_states)} samples → {args.output}")
    print(f"Skipped: {skipped}")
    print(f"hidden_states shape: {dataset['hidden_states'].shape}")
    print(f"gt_values shape:     {dataset['gt_values'].shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
