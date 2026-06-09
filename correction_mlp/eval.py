#!/usr/bin/env python3
"""
Evaluate fine-tuned v5 model WITH and WITHOUT CorrectionMLP.
Reports vector L2, distance MAE, and all-10 RMSE side by side.
"""
from __future__ import annotations
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))
from correction_mlp.model import CorrectionMLP
from correction_mlp.value_mlp import ValueCorrectionMLP
from correction_mlp.collect_data import (
    extract_json_block,
    get_10_values_from_json,
    find_number_char_spans,
    char_spans_to_token_indices,
    get_gt_values,
    resolve_image,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter",      type=Path,
                   default=PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v5/adapter")
    p.add_argument("--mlp-dir",      type=Path,
                   default=PROJECT / "correction_mlp/checkpoints")
    p.add_argument("--value-mlp-dir", type=Path,
                   default=PROJECT / "correction_mlp/checkpoints_value")
    p.add_argument("--jsonl",        type=Path,
                   default=PROJECT / "qwen3_vl_spatial/data_v5/val.jsonl")
    p.add_argument("--image-root",   type=Path, default=PROJECT)
    p.add_argument("--output-dir",   type=Path,
                   default=PROJECT / "correction_mlp/eval_results")
    p.add_argument("--max-samples",  type=int,  default=200)
    p.add_argument("--random-sample", action="store_true")
    p.add_argument("--seed",         type=int,  default=42)
    p.add_argument("--max-new-tokens", type=int, default=512)
    return p.parse_args()


def load_norm_stats(mlp_dir: Path):
    with open(mlp_dir / "norm_stats.json") as f:
        d = json.load(f)
    mean = torch.tensor(d["mean"], dtype=torch.float32)
    std  = torch.tensor(d["std"],  dtype=torch.float32)
    return mean, std


def vec_l2(pred: list[float], gt: list[float]) -> float:
    # indices 6,7,8 = vector_object_1_to_2_m
    return math.sqrt(sum((pred[i] - gt[i]) ** 2 for i in [6, 7, 8]))


def dist_mae(pred: list[float], gt: list[float]) -> float:
    return abs(pred[9] - gt[9])


def all10_rmse(pred: list[float], gt: list[float]) -> float:
    return math.sqrt(sum((p - g) ** 2 for p, g in zip(pred, gt)) / 10)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── load rows ─────────────────────────────────────────────────────────────
    rows = []
    with args.jsonl.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.random_sample and len(rows) > args.max_samples:
        random.seed(args.seed)
        rows = random.sample(rows, args.max_samples)
    else:
        rows = rows[:args.max_samples]
    print(f"Evaluating {len(rows)} samples", flush=True)

    # ── load model ────────────────────────────────────────────────────────────
    print("Loading fine-tuned model...", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True,
        use_gradient_checkpointing=False,
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    FastVisionModel.for_inference(model)
    model.eval()

    # ── load hidden-state MLP ─────────────────────────────────────────────────
    print("Loading CorrectionMLP (hidden states)...", flush=True)
    norm_mean, norm_std = load_norm_stats(args.mlp_dir)
    mlp = CorrectionMLP()
    mlp.load_state_dict(torch.load(args.mlp_dir / "best.pt", map_location="cpu"))
    mlp.eval()

    # ── load value-only MLP (optional) ────────────────────────────────────────
    val_mlp = None
    val_norm_mean = val_norm_std = None
    vmlp_dir = args.value_mlp_dir
    if (vmlp_dir / "best.pt").exists() and (vmlp_dir / "norm_stats.json").exists():
        print("Loading ValueCorrectionMLP...", flush=True)
        val_norm_mean, val_norm_std = load_norm_stats(vmlp_dir)
        val_mlp = ValueCorrectionMLP()
        val_mlp.load_state_dict(torch.load(vmlp_dir / "best.pt", map_location="cpu"))
        val_mlp.eval()
    else:
        print("ValueCorrectionMLP checkpoint not found — skipping.", flush=True)

    last_layer = model.base_model.model.language_model.layers[-1]

    # ── accumulators ──────────────────────────────────────────────────────────
    raw_vec_l2    = []
    raw_dist_mae  = []
    raw_all10     = []
    mlp_vec_l2    = []
    mlp_dist_mae  = []
    mlp_all10     = []
    vmlp_vec_l2   = []
    vmlp_dist_mae = []
    vmlp_all10    = []
    parse_failures = 0
    mlp_failures   = 0
    vmlp_failures  = 0
    per_sample     = []   # for per-sample predictions file

    for i, row in enumerate(rows):
        img_path = resolve_image(args.image_root, row["image_rel_path"])
        if img_path is None:
            parse_failures += 1
            continue
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            parse_failures += 1
            continue

        gt_vals = get_gt_values(row)
        if gt_vals is None:
            parse_failures += 1
            continue

        # ── generate with hook ────────────────────────────────────────────────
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

        captured_hs = []
        def _hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if hs is not None:
                captured_hs.append(hs[:, -1, :].detach().cpu().float())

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

        # ── parse raw predictions ─────────────────────────────────────────────
        pred_json, json_start, _ = extract_json_block(response_text)
        if pred_json is None:
            parse_failures += 1
            continue
        pred_vals = get_10_values_from_json(pred_json)
        if pred_vals is None:
            parse_failures += 1
            continue

        # record raw metrics
        raw_vec_l2.append(vec_l2(pred_vals, gt_vals))
        raw_dist_mae.append(dist_mae(pred_vals, gt_vals))
        raw_all10.append(all10_rmse(pred_vals, gt_vals))
        rec = {
            "idx": i,
            "dataset_name": row.get("dataset_name", ""),
            "image_rel_path": row.get("image_rel_path", ""),
            "pred_vals": pred_vals,
            "gt_vals":   gt_vals,
            "raw_vec_l2":  vec_l2(pred_vals, gt_vals),
            "raw_dist_mae": dist_mae(pred_vals, gt_vals),
            "raw_all10_rmse": all10_rmse(pred_vals, gt_vals),
            "hs_mlp_vec_l2": None,
            "hs_mlp_dist_mae": None,
            "vmlp_vec_l2": None,
            "vmlp_dist_mae": None,
        }
        per_sample.append(rec)

        # ── MLP correction ────────────────────────────────────────────────────
        try:
            resp_enc = tokenizer(
                text=response_text,
                return_offsets_mapping=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            offsets = resp_enc["offset_mapping"][0]
            char_spans = find_number_char_spans(response_text, json_start, pred_vals)
            if char_spans is None:
                raise ValueError("char spans failed")
            token_groups = char_spans_to_token_indices(char_spans, offsets, 0)
            if any(len(g) == 0 for g in token_groups):
                raise ValueError("empty token group")
            if not captured_hs:
                raise ValueError("no hidden states")

            gen_hs_t = torch.cat(captured_hs, dim=0)  # (gen_len, 4096)
            group_vecs = []
            for group in token_groups:
                group_t = torch.tensor(group, dtype=torch.long)
                group_t = group_t[group_t < gen_hs_t.shape[0]]
                if len(group_t) == 0:
                    raise ValueError("group out of range")
                group_vecs.append(gen_hs_t[group_t].mean(0))
            if len(group_vecs) != 10:
                raise ValueError(f"only {len(group_vecs)} groups")

            hs = torch.stack(group_vecs, dim=0).unsqueeze(0)  # (1, 10, 4096)
            with torch.no_grad():
                corrected_norm = mlp(hs)[0]  # (10,)
            corrected_vals = (corrected_norm * norm_std + norm_mean).tolist()

            mlp_vec_l2.append(vec_l2(corrected_vals, gt_vals))
            mlp_dist_mae.append(dist_mae(corrected_vals, gt_vals))
            mlp_all10.append(all10_rmse(corrected_vals, gt_vals))
            rec["hs_mlp_vec_l2"]  = vec_l2(corrected_vals, gt_vals)
            rec["hs_mlp_dist_mae"] = dist_mae(corrected_vals, gt_vals)

        except Exception as e:
            mlp_failures += 1

        # ── value-only MLP correction ─────────────────────────────────────────
        if val_mlp is not None:
            try:
                pv = torch.tensor(pred_vals, dtype=torch.float32)
                pv_norm = (pv - val_norm_mean) / val_norm_std
                with torch.no_grad():
                    cv_norm = val_mlp(pv_norm.unsqueeze(0))[0]
                cv = (cv_norm * val_norm_std + val_norm_mean).tolist()
                vmlp_vec_l2.append(vec_l2(cv, gt_vals))
                vmlp_dist_mae.append(dist_mae(cv, gt_vals))
                vmlp_all10.append(all10_rmse(cv, gt_vals))
                rec["vmlp_vec_l2"]  = vec_l2(cv, gt_vals)
                rec["vmlp_dist_mae"] = dist_mae(cv, gt_vals)
            except Exception:
                vmlp_failures += 1

        if (i + 1) % 20 == 0:
            n = len(raw_vec_l2)
            nm = len(mlp_vec_l2)
            print(f"  [{i+1}/{len(rows)}] parsed={n} mlp_ok={nm} "
                  f"raw_vec={np.mean(raw_vec_l2)*100:.1f}cm "
                  f"mlp_vec={np.mean(mlp_vec_l2)*100:.1f}cm" if mlp_vec_l2 else
                  f"  [{i+1}/{len(rows)}] parsed={n} mlp_ok={nm}",
                  flush=True)

    # ── results ───────────────────────────────────────────────────────────────
    def stats(vals):
        if not vals:
            return {"mean": None, "median": None, "p90": None}
        return {
            "mean":   float(np.mean(vals)),
            "median": float(np.median(vals)),
            "p90":    float(np.percentile(vals, 90)),
        }

    metrics = {
        "total_samples":   len(rows),
        "parse_failures":  parse_failures,
        "parsed_samples":  len(raw_vec_l2),
        "mlp_failures":    mlp_failures,
        "mlp_samples":     len(mlp_vec_l2),
        "vmlp_failures":   vmlp_failures,
        "vmlp_samples":    len(vmlp_vec_l2),
        "raw": {
            "vector_l2_m":    stats(raw_vec_l2),
            "distance_mae_m": stats(raw_dist_mae),
            "all10_rmse_m":   stats(raw_all10),
        },
        "hs_mlp_corrected": {
            "vector_l2_m":    stats(mlp_vec_l2),
            "distance_mae_m": stats(mlp_dist_mae),
            "all10_rmse_m":   stats(mlp_all10),
        },
        "value_mlp_corrected": {
            "vector_l2_m":    stats(vmlp_vec_l2),
            "distance_mae_m": stats(vmlp_dist_mae),
            "all10_rmse_m":   stats(vmlp_all10),
        },
    }

    out_file = args.output_dir / "eval_metrics.json"
    out_file.write_text(json.dumps(metrics, indent=2))

    per_sample_file = args.output_dir / "per_sample.jsonl"
    with open(per_sample_file, "w") as f:
        for rec in per_sample:
            f.write(json.dumps(rec) + "\n")

    # ── print table ───────────────────────────────────────────────────────────
    W = 76
    print("\n" + "=" * W)
    print(f"{'Metric':<22} {'Raw':>14} {'HS-MLP':>14} {'Value-MLP':>14} {'(n)':>6}")
    print("=" * W)

    def fmt(v, scale=100, unit="cm"):
        return f"{v*scale:.2f}{unit}" if v is not None else "N/A"

    def trow(label, raw_v, hs_v, vv, n):
        return f"{label:<22} {fmt(raw_v):>14} {fmt(hs_v):>14} {fmt(vv):>14} {n:>6}"

    r = metrics["raw"]
    h = metrics["hs_mlp_corrected"]
    v = metrics["value_mlp_corrected"]
    n_r, n_h, n_v = len(raw_vec_l2), len(mlp_vec_l2), len(vmlp_vec_l2)

    print(trow("Vector L2 (mean)",   r["vector_l2_m"]["mean"],    h["vector_l2_m"]["mean"],    v["vector_l2_m"]["mean"],    n_r))
    print(trow("Vector L2 (median)", np.median(raw_vec_l2) if raw_vec_l2 else None,
                                     np.median(mlp_vec_l2) if mlp_vec_l2 else None,
                                     np.median(vmlp_vec_l2) if vmlp_vec_l2 else None, n_r))
    print(trow("Vector L2 (p90)",    np.percentile(raw_vec_l2,90) if raw_vec_l2 else None,
                                     np.percentile(mlp_vec_l2,90) if mlp_vec_l2 else None,
                                     np.percentile(vmlp_vec_l2,90) if vmlp_vec_l2 else None, n_r))
    print("-" * W)
    print(trow("Distance MAE (mean)", r["distance_mae_m"]["mean"], h["distance_mae_m"]["mean"], v["distance_mae_m"]["mean"], n_r))
    print("-" * W)
    print(trow("All-10 RMSE (mean)",  r["all10_rmse_m"]["mean"],   h["all10_rmse_m"]["mean"],   v["all10_rmse_m"]["mean"],  n_r))
    print("=" * W)
    print(f"Parsed: {n_r}/{len(rows)}  |  HS-MLP: {n_h}/{n_r}  |  Value-MLP: {n_v}/{n_r}")
    print(f"Results saved: {out_file}")


if __name__ == "__main__":
    main()
