#!/usr/bin/env python3
"""
Evaluate VJepaQwen3VL on the real val set.
Reports vec_l2, dist_mae, all10_rmse for comparison with v6 (2.03cm).

Usage:
  venv_qwen3/bin/python3 -u vjepa_qwen/eval.py [--phase {1,2}] [--max-samples 500]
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
import torchvision.transforms.functional as TF
from PIL import Image
from transformers import AutoModel, AutoProcessor
from peft import PeftModel

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))

from correction_mlp.collect_data import extract_json_block, get_10_values_from_json
from vjepa_qwen.model   import VJepaQwen3VL
from vjepa_qwen.collator import IMAGE_SIZE, _MEAN, _STD, _GRID_THW_SINGLE

QWEN_MODEL_ID  = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
VJEPA_MODEL_ID = "facebook/vjepa2-vith-fpc64-256"
VAL_JSONL      = PROJECT / "real_dataset_v6_val.jsonl"
PHASE1_DIR     = PROJECT / "vjepa_qwen/runs/phase1"
PHASE2_DIR     = PROJECT / "vjepa_qwen/runs/phase2"
OUT_DIR        = PROJECT / "vjepa_qwen/eval_results"

MAX_NEW_TOKENS = 512
SEED = 42

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Metrics ────────────────────────────────────────────────────────────────────
def vec_l2(p, g):
    return math.sqrt(sum((p[j]-g[j])**2 for j in [6,7,8]))

def dist_mae(p, g):
    return abs(p[9] - g[9])

def all10_rmse(p, g):
    return math.sqrt(sum((a-b)**2 for a,b in zip(p,g)) / 10)

def stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    return {"mean": float(np.mean(v)), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "n": len(v)}

def get_gt(row):
    try:
        return (row["target_object_1_translation_m"] +
                row["target_object_2_translation_m"] +
                row["target_vector_object_1_to_2_m"] +
                [row["target_distance_m"]])
    except Exception:
        return None


def load_vjepa_image(img_path: Path) -> torch.Tensor:
    """Load, resize to 256×256, apply ImageNet normalisation → (1, 3, 256, 256)."""
    img = Image.open(img_path).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    t = TF.to_tensor(img)         # (3,256,256) [0,1]
    t = (t - _MEAN) / _STD
    return t.unsqueeze(0)         # (1, 3, 256, 256)


def build_prompt(row, processor) -> tuple[str, torch.Tensor]:
    """Build tokenised prompt returning (text_prompt, pixel_values_for_display)."""
    # We use row["question"] as the user message (same format as v6)
    messages = [{"role": "user", "content": [
        {"type": "text", "text": row["question"]},
    ]}]
    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return text_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, default=2, choices=[1, 2],
                        help="Which checkpoint to evaluate (phase 1 or 2)")
    parser.add_argument("--max-samples", type=int, default=500)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load V-JEPA ────────────────────────────────────────────────────────────
    print("Loading V-JEPA...", flush=True)
    vjepa_model = AutoModel.from_pretrained(VJEPA_MODEL_ID, torch_dtype=torch.float16)
    vjepa_model.eval()
    for p in vjepa_model.parameters():
        p.requires_grad = False

    # ── Load Qwen3-VL-8B (pre-quantized 4-bit) + attach V-JEPA adapter ───────
    print("Loading Qwen3-VL-8B-Instruct (pre-quantized 4-bit)...", flush=True)
    model = VJepaQwen3VL.from_pretrained_with_vjepa(
        QWEN_MODEL_ID,
        vjepa_model=vjepa_model,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    primary_device = next(model.model.language_model.parameters()).device
    model.vjepa_adapter.to(primary_device)

    # Load proj + optional LoRA
    if args.phase == 2:
        lora_dir = PHASE2_DIR / "lora_adapter"
        proj_ckpt = PHASE2_DIR / "proj_final.pt"
        if lora_dir.exists():
            print(f"  Loading LoRA from {lora_dir}", flush=True)
            model = PeftModel.from_pretrained(model, str(lora_dir))
        else:
            print(f"  WARNING: Phase 2 LoRA not found", flush=True)
            proj_ckpt = None
    else:
        proj_ckpt = PHASE1_DIR / "proj_final.pt"

    vjepa_adapter = model.vjepa_adapter if hasattr(model, "vjepa_adapter") else model.base_model.model.vjepa_adapter
    if proj_ckpt and proj_ckpt.exists():
        print(f"  Loading proj from {proj_ckpt}", flush=True)
        vjepa_adapter.proj.load_state_dict(
            torch.load(proj_ckpt, map_location="cpu")
        )

    model.eval()

    # ── Processor — merge_size=1 to match 256 image tokens ───────────────────
    processor = AutoProcessor.from_pretrained(QWEN_MODEL_ID)
    if hasattr(processor, "image_processor"):
        processor.image_processor.merge_size = 1   # 256 tokens per image

    # ── Load val samples ──────────────────────────────────────────────────────
    print(f"\nLoading val set: {VAL_JSONL}", flush=True)
    rows = [json.loads(l) for l in VAL_JSONL.read_text().splitlines() if l.strip()]
    random.seed(SEED)
    selected = random.sample(rows, min(args.max_samples, len(rows)))
    print(f"  Evaluating {len(selected)} samples", flush=True)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    l2_list, dist_list, rmse_list = [], [], []
    parse_ok = 0
    records  = []

    for i, row in enumerate(selected):
        gt_vals  = get_gt(row)
        img_path = PROJECT / row["image_rel_path"]

        rec = {"sample_id": row.get("sample_id"), "dataset_name": row.get("dataset_name"),
               "vec_l2": None, "dist_mae": None, "all10_rmse": None, "parse_ok": False}

        if gt_vals is None or not img_path.exists():
            records.append(rec); continue

        try:
            vjepa_pv = load_vjepa_image(img_path).to(device)  # (1,3,256,256)
        except Exception:
            records.append(rec); continue

        # Build prompt with image placeholder (merge_size=1 → 256 placeholder tokens).
        pil_img = Image.open(img_path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        messages = [{"role": "user", "content": [
            {"type": "image",  "image": pil_img},
            {"type": "text",   "text": row["question"]},
        ]}]
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Tokenise — pass image so processor inserts 256 placeholder tokens in input_ids.
        # We extract only input_ids + attention_mask; pixel_values are handled by V-JEPA.
        text_enc = processor(
            text=text_prompt, images=[pil_img], return_tensors="pt"
        )
        input_ids      = text_enc["input_ids"].to(device)
        attention_mask = text_enc["attention_mask"].to(device)
        prompt_len = input_ids.shape[1]

        # V-JEPA grid: [[1, 16, 16]] for one 256×256 image
        vjepa_grid = torch.tensor([[1, 16, 16]], dtype=torch.long, device=device)

        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                vjepa_pixel_values=vjepa_pv,
                vjepa_image_grid_thw=vjepa_grid,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        response = processor.decode(
            gen_ids[0][prompt_len:], skip_special_tokens=True
        )

        pred_json, _, _ = extract_json_block(response)
        pred_vals = get_10_values_from_json(pred_json) if pred_json else None

        if pred_vals is not None:
            l2 = vec_l2(pred_vals, gt_vals)
            dm = dist_mae(pred_vals, gt_vals)
            rm = all10_rmse(pred_vals, gt_vals)
            rec.update({"vec_l2": l2, "dist_mae": dm, "all10_rmse": rm, "parse_ok": True})
            l2_list.append(l2); dist_list.append(dm); rmse_list.append(rm)
            parse_ok += 1

        records.append(rec)

        if (i+1) % 50 == 0:
            n = len(l2_list)
            msg = (f"  [{i+1}/{len(selected)}] parsed={n} "
                   f"vec_l2={np.mean(l2_list)*100:.2f}cm "
                   f"dist_mae={np.mean(dist_list)*100:.2f}cm") if n else \
                  f"  [{i+1}/{len(selected)}] parsed=0"
            print(msg, flush=True)

    # ── Save & print results ───────────────────────────────────────────────────
    summary = {
        "model": f"vjepa_qwen_phase{args.phase}",
        "n_evaluated": len(selected), "n_parsed": parse_ok,
        "vec_l2_m":     stats(l2_list),
        "dist_mae_m":   stats(dist_list),
        "all10_rmse_m": stats(rmse_list),
    }
    suffix = f"phase{args.phase}"
    (OUT_DIR / f"summary_{suffix}.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / f"per_sample_{suffix}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )

    print("\n" + "="*60, flush=True)
    print(f"  V-JEPA + Qwen3-VL — Phase {args.phase} Eval Results", flush=True)
    print("="*60, flush=True)
    print(f"  Parsed: {parse_ok}/{len(selected)}", flush=True)
    if l2_list:
        print(f"\n  Vector L2  — mean={np.mean(l2_list)*100:.2f}cm  "
              f"median={np.median(l2_list)*100:.2f}cm  "
              f"p90={np.percentile(l2_list,90)*100:.2f}cm", flush=True)
        print(f"  Dist MAE   — mean={np.mean(dist_list)*100:.2f}cm", flush=True)
        print(f"  All10 RMSE — mean={np.mean(rmse_list)*100:.2f}cm", flush=True)
        print(f"\n  (v6 baseline: vec_l2=2.03cm, dist_mae=1.67cm)", flush=True)
    print(f"\n  Saved: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
