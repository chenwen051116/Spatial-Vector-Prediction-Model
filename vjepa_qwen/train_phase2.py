#!/usr/bin/env python3
"""
Joint training: V-JEPA proj + LoRA on the spatial reasoning task.

Architecture:
  V-JEPA (frozen) → Linear(1280→4096, zero-init) → LLM (LoRA) → JSON output

Frozen:  V-JEPA encoder + Qwen LLM base weights
Trained: vjepa_adapter.proj  (Linear 1280→4096)
         LoRA adapters on LLM attention layers

No Phase 1 needed. proj and LoRA co-learn from scratch.
Image tokens: 256 per image (spatial_merge_size=1, no merge step).

Saves:
  vjepa_qwen/runs/phase2/proj_final.pt    — projection weights
  vjepa_qwen/runs/phase2/lora_adapter/   — PEFT LoRA adapter
"""
from __future__ import annotations
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

import json
import math
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, AutoModel
from peft import LoraConfig, get_peft_model, TaskType

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))

from vjepa_qwen.model    import VJepaQwen3VL
from vjepa_qwen.collator import VJepaCollator

# ── Config ─────────────────────────────────────────────────────────────────────
QWEN_MODEL_ID  = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
VJEPA_MODEL_ID = "facebook/vjepa2-vith-fpc64-256"
TRAIN_JSONL    = PROJECT / "real_dataset_combined_v5fmt.jsonl"
OUT_DIR        = PROJECT / "vjepa_qwen/runs/phase2"
SEED           = 42
EPOCHS         = 5
BATCH_SIZE     = 1
GRAD_ACCUM     = 16       # effective batch = 16
LR_PROJ        = 2e-6     # reduced: 5e-6 caused NaN at step~17 optimizer steps
LR_LORA        = 2e-6     # reduced alongside proj
WARMUP_STEPS   = 400      # longer warmup to build momentum before full LR
MAX_LEN        = 1536     # longer to fit 256 image tokens + text
VAL_SPLIT      = 0.02
MAX_VAL        = 100      # faster evals (was 500 → 8min overhead per checkpoint)
LOG_EVERY      = 20
SAVE_EVERY     = 500      # eval every 500 steps instead of 100
LORA_R         = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.0
LORA_TARGETS   = ["q_proj", "v_proj", "k_proj", "o_proj"]
# Phase 1 proj (MSE-distilled, scale-calibrated) takes priority over phase2 resume
PHASE1_PROJ    = PROJECT / "vjepa_qwen/runs/phase1_proj/best_proj.pt"
RESUME_PROJ    = OUT_DIR / "proj_final.pt"
RESUME_LORA    = OUT_DIR / "lora_adapter"
# ───────────────────────────────────────────────────────────────────────────────

OUT_DIR.mkdir(parents=True, exist_ok=True)
random.seed(SEED); torch.manual_seed(SEED)


class JsonlDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        return self.rows[idx]


def build_dataloaders(processor, image_root):
    print("Loading JSONL...", flush=True)
    rows = [json.loads(l) for l in TRAIN_JSONL.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if (PROJECT / r["image_rel_path"]).exists()]
    print(f"  {len(rows)} valid rows", flush=True)
    random.shuffle(rows)
    n_val = min(MAX_VAL, int(len(rows) * VAL_SPLIT))
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    print(f"  Train: {len(train_rows)}  Val: {len(val_rows)}", flush=True)
    collator = VJepaCollator(processor, image_root, max_length=MAX_LEN)
    train_dl = DataLoader(JsonlDataset(train_rows), batch_size=BATCH_SIZE,
                          shuffle=True,  collate_fn=collator, num_workers=2, pin_memory=True)
    val_dl   = DataLoader(JsonlDataset(val_rows),   batch_size=BATCH_SIZE,
                          shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
    return train_dl, val_dl


def evaluate(model, val_dl, device):
    model.eval()
    total_loss, total_tok = 0.0, 0
    with torch.no_grad():
        for batch in val_dl:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                vjepa_pixel_values=batch["vjepa_pixel_values"],
                vjepa_image_grid_thw=batch["vjepa_image_grid_thw"],
            )
            if out.loss is None or out.loss.isnan():
                continue
            n_tok = (batch["labels"] != -100).sum().item()
            total_loss += out.loss.item() * n_tok
            total_tok  += n_tok
    model.train()
    return total_loss / max(total_tok, 1)


def get_lr(step, warmup, total, lr_max, lr_min):
    if step < warmup:
        return lr_max * step / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # ── V-JEPA (frozen) ───────────────────────────────────────────────────────
    print("Loading V-JEPA...", flush=True)
    vjepa_model = AutoModel.from_pretrained(VJEPA_MODEL_ID, torch_dtype=torch.float16)
    vjepa_model.eval()
    for p in vjepa_model.parameters():
        p.requires_grad = False

    # ── Qwen3-VL + V-JEPA adapter ─────────────────────────────────────────────
    print("Loading Qwen3-VL-8B (4-bit)...", flush=True)
    model = VJepaQwen3VL.from_pretrained_with_vjepa(
        QWEN_MODEL_ID, vjepa_model=vjepa_model,
        device_map="auto", torch_dtype=torch.float16,
    )
    primary_device = next(model.model.language_model.parameters()).device
    model.vjepa_adapter.to(primary_device)  # proj stays float32

    # Freeze everything; LoRA will add trainable params on top
    for p in model.parameters():
        p.requires_grad = False

    # ── LoRA on LLM ───────────────────────────────────────────────────────────
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        lora_dropout=LORA_DROPOUT,
        bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)

    # Unfreeze all proj params — output LN gamma was calibrated by Phase 1,
    # so it starts at the correct scale (not 0.01) and trains stably
    for p in model.base_model.model.vjepa_adapter.proj.parameters():
        p.requires_grad = True
    n_proj = sum(p.numel() for p in model.base_model.model.vjepa_adapter.proj.parameters())
    print(f"  proj trainable params: {n_proj:,}", flush=True)

    model.print_trainable_parameters()

    # ── Load checkpoint: Phase 1 proj takes priority ──────────────────────────
    if PHASE1_PROJ.exists():
        print(f"Loading Phase 1 proj (MSE-distilled): {PHASE1_PROJ}", flush=True)
        proj_sd = torch.load(PHASE1_PROJ, map_location=primary_device)
        model.base_model.model.vjepa_adapter.proj.load_state_dict(proj_sd)
        print("  Phase 1 proj loaded.", flush=True)
    elif RESUME_PROJ.exists() and RESUME_LORA.exists():
        print(f"Resuming from Phase 2 checkpoint: {RESUME_PROJ}", flush=True)
        proj_sd = torch.load(RESUME_PROJ, map_location=primary_device)
        model.base_model.model.vjepa_adapter.proj.load_state_dict(proj_sd)
        from peft import set_peft_model_state_dict
        import safetensors.torch as st
        lora_sd = st.load_file(str(RESUME_LORA / "adapter_model.safetensors"),
                               device=str(primary_device))
        set_peft_model_state_dict(model, lora_sd)
        print("  Phase 2 checkpoint loaded.", flush=True)

    # ── Processor + Dataloaders ───────────────────────────────────────────────
    processor = AutoProcessor.from_pretrained(QWEN_MODEL_ID)
    train_dl, val_dl = build_dataloaders(processor, PROJECT)

    # ── Separate optimizers: proj gets higher LR ──────────────────────────────
    proj_params = list(model.base_model.model.vjepa_adapter.proj.parameters())
    lora_params = [p for p in model.parameters()
                   if p.requires_grad and not any(p is q for q in proj_params)]
    optimizer = torch.optim.AdamW([
        {"params": proj_params, "lr": LR_PROJ},
        {"params": lora_params, "lr": LR_LORA},
    ], weight_decay=1e-2)

    total_steps = math.ceil(len(train_dl) / GRAD_ACCUM) * EPOCHS
    trainable   = proj_params + lora_params

    # ── Training loop ─────────────────────────────────────────────────────────
    model.train()
    global_step   = 0
    best_val_loss = float("inf")
    running_loss  = 0.0

    for epoch in range(EPOCHS):
        print(f"\n=== Epoch {epoch+1}/{EPOCHS} ===", flush=True)
        optimizer.zero_grad()

        for step, batch in enumerate(train_dl):
            # Manual LR schedule with warmup
            lr_proj = get_lr(global_step, WARMUP_STEPS, total_steps, LR_PROJ, LR_PROJ * 0.1)
            lr_lora = get_lr(global_step, WARMUP_STEPS, total_steps, LR_LORA, LR_LORA * 0.1)
            optimizer.param_groups[0]["lr"] = lr_proj
            optimizer.param_groups[1]["lr"] = lr_lora

            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                vjepa_pixel_values=batch["vjepa_pixel_values"],
                vjepa_image_grid_thw=batch["vjepa_image_grid_thw"],
            )
            if out.loss is None or out.loss.isnan() or out.loss.isinf():
                print(f"  [step {step}] skipping NaN/Inf loss", flush=True)
                optimizer.zero_grad()
                continue

            loss = out.loss / GRAD_ACCUM
            loss.backward()
            running_loss += loss.item() * GRAD_ACCUM

            if (step + 1) % GRAD_ACCUM == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 0.1)
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    print(f"  [step {global_step}] NaN/Inf grad norm, skipping optimizer step", flush=True)
                    optimizer.zero_grad()
                    global_step += 1
                    continue
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % LOG_EVERY == 0:
                    avg = running_loss / (LOG_EVERY * GRAD_ACCUM)
                    running_loss = 0.0
                    print(f"  step={global_step}  loss={avg:.4f}  "
                          f"lr_proj={lr_proj:.1e}  lr_lora={lr_lora:.1e}", flush=True)

                if global_step % SAVE_EVERY == 0:
                    val_loss = evaluate(model, val_dl, device)
                    print(f"  [step {global_step}] val_loss={val_loss:.4f}", flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        _save(model, OUT_DIR)
                        print("  Saved best checkpoint.", flush=True)

        val_loss = evaluate(model, val_dl, device)
        print(f"  [epoch {epoch+1}] val_loss={val_loss:.4f}", flush=True)
        _save(model, OUT_DIR / f"epoch{epoch+1}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save(model, OUT_DIR)
            print("  New best! Saved.", flush=True)

    print(f"\nDone. Best val_loss={best_val_loss:.4f}", flush=True)


def _save(model, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "lora_adapter"))
    torch.save(
        model.base_model.model.vjepa_adapter.proj.state_dict(),
        out_dir / "proj_final.pt",
    )
    print(f"  Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
