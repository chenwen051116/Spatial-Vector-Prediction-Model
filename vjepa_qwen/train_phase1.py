#!/usr/bin/env python3
"""
Phase 1 (MSE Distillation): Train the V-JEPA projection MLP (merger) to match
Qwen3-VL's original visual encoder output.

Loss: MSE(vjepa_adapter(img), qwen_visual(img).detach())

No LLM involvement → no gradient explosion through frozen transformer layers.

Frozen:  V-JEPA encoder + all Qwen weights (incl. Qwen's built-in visual encoder)
Trained: vjepa_adapter.merger  (LayerNorm + 2 × Linear)

Data:  real_dataset_combined_v5fmt.jsonl  (image paths, no text needed)
Goal:  val MSE plateaus  (≈ 2–5 epochs)
Saves: vjepa_qwen/runs/phase1/best_merger.pt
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from PIL import Image
from transformers import AutoProcessor, AutoModel

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))

from vjepa_qwen.model    import VJepaQwen3VL
from vjepa_qwen.collator import IMAGE_SIZE, _MEAN, _STD

# ── Config ─────────────────────────────────────────────────────────────────────
QWEN_MODEL_ID  = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
VJEPA_MODEL_ID = "facebook/vjepa2-vith-fpc64-256"
TRAIN_JSONL    = PROJECT / "real_dataset_combined_v5fmt.jsonl"
OUT_DIR        = PROJECT / "vjepa_qwen/runs/phase1"
SEED           = 42
EPOCHS         = 5
BATCH_SIZE     = 4       # more images per step since no LLM needed
GRAD_ACCUM     = 4       # effective batch = 16
LR             = 1e-3    # higher LR safe: only merger involved
VAL_SPLIT      = 0.02
MAX_VAL        = 500
LOG_EVERY      = 50
SAVE_EVERY     = 500
# ───────────────────────────────────────────────────────────────────────────────

OUT_DIR.mkdir(parents=True, exist_ok=True)
random.seed(SEED); torch.manual_seed(SEED)


# ── Simple image-only dataset ─────────────────────────────────────────────────

class ImageDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        return self.rows[idx]


def _load_resize(path) -> Image.Image:
    return Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)


def _to_vjepa(img: Image.Image) -> torch.Tensor:
    """PIL → (3, 256, 256) ImageNet-normalised float32."""
    t = TF.to_tensor(img)   # [0,1]
    return (t - _MEAN) / _STD


class DistilCollator:
    """
    Produces two views of each image:
      qwen_pixel_values / qwen_image_grid_thw  — for Qwen's built-in ViT (target)
      vjepa_pixel_values                        — ImageNet-normalised (for V-JEPA adapter)
    No text tokenisation needed.
    """
    def __init__(self, processor, image_root):
        self.processor  = processor
        self.image_root = Path(image_root)

    def __call__(self, batch):
        images = []
        for row in batch:
            try:
                img = _load_resize(self.image_root / row["image_rel_path"])
            except Exception:
                img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
            images.append(img)

        # ── Qwen processor → pixel_values + image_grid_thw ────────────────────
        texts = []
        for img in images:
            msg = [{"role": "user", "content": [{"type": "image", "image": img}]}]
            texts.append(self.processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=False
            ))
        qwen_enc = self.processor(
            text=texts, images=images, return_tensors="pt", padding=True
        )

        # ── V-JEPA: ImageNet-normalised tensors ───────────────────────────────
        vjepa_pv = torch.stack([_to_vjepa(img) for img in images])  # (B, 3, 256, 256)

        return {
            "qwen_pixel_values":   qwen_enc["pixel_values"],
            "qwen_image_grid_thw": qwen_enc["image_grid_thw"],
            "vjepa_pixel_values":  vjepa_pv,
        }


# ── Helpers ───────────────────────────────────────────────────────────────────

def compute_loss(model, batch, visual_device):
    """MSE between Qwen visual embeddings (target) and V-JEPA adapter (prediction)."""
    qwen_pv  = batch["qwen_pixel_values"].to(visual_device, dtype=torch.float16)
    qwen_thw = batch["qwen_image_grid_thw"].to(visual_device)
    vjepa_pv = batch["vjepa_pixel_values"].to(visual_device)

    # Target: Qwen visual embeddings (frozen, no grad)
    with torch.no_grad():
        target, _ = model.model.visual(qwen_pv, grid_thw=qwen_thw)
    target = target.float().detach()  # (B*64, 4096)

    # Prediction: V-JEPA adapter merger
    pred, _ = model.vjepa_adapter(vjepa_pv.to(dtype=model.vjepa_adapter.dtype))
    pred = pred.float()  # (B*64, 4096)

    return F.mse_loss(pred, target)


def evaluate(model, val_dl, visual_device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in val_dl:
            loss = compute_loss(model, batch, visual_device)
            total += loss.item(); n += 1
    model.train()
    return total / max(n, 1)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # ── Load V-JEPA (frozen) ──────────────────────────────────────────────────
    print("Loading V-JEPA...", flush=True)
    vjepa_model = AutoModel.from_pretrained(VJEPA_MODEL_ID, torch_dtype=torch.float16)
    vjepa_model.eval()
    for p in vjepa_model.parameters():
        p.requires_grad = False
    print("  V-JEPA loaded.", flush=True)

    # ── Load Qwen3-VL (pre-quantized 4-bit) + attach V-JEPA adapter ──────────
    print("Loading Qwen3-VL-8B-Instruct (4-bit)...", flush=True)
    model = VJepaQwen3VL.from_pretrained_with_vjepa(
        QWEN_MODEL_ID,
        vjepa_model=vjepa_model,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    # Identify device hosting the Qwen visual encoder and LLM
    visual_device = next(model.model.visual.parameters()).device
    primary_device = next(model.model.language_model.parameters()).device
    print(f"  visual_device={visual_device}  llm_device={primary_device}", flush=True)

    # Move vjepa_adapter to same device as Qwen visual encoder (float32 for stable grads)
    model.vjepa_adapter.to(visual_device)

    # Freeze everything; unfreeze only merger
    for p in model.parameters():
        p.requires_grad = False
    for p in model.vjepa_adapter.merger.parameters():
        p.requires_grad = True

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_train:,}", flush=True)

    # ── Processor + Dataloaders ───────────────────────────────────────────────
    print("Loading processor...", flush=True)
    processor = AutoProcessor.from_pretrained(QWEN_MODEL_ID)

    print("Loading JSONL...", flush=True)
    rows = [json.loads(l) for l in TRAIN_JSONL.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if (PROJECT / r["image_rel_path"]).exists()]
    print(f"  {len(rows)} rows with existing images", flush=True)
    random.shuffle(rows)
    n_val = min(MAX_VAL, int(len(rows) * VAL_SPLIT))
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    print(f"  Train: {len(train_rows)}  Val: {len(val_rows)}", flush=True)

    collator = DistilCollator(processor, PROJECT)
    train_dl = DataLoader(
        ImageDataset(train_rows), batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collator, num_workers=2, pin_memory=True,
    )
    val_dl = DataLoader(
        ImageDataset(val_rows), batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collator, num_workers=2, pin_memory=True,
    )

    # ── Optimizer + Scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=1e-2,
    )
    total_steps = math.ceil(len(train_dl) / GRAD_ACCUM) * EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=LR * 0.1,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    model.train()
    global_step = 0
    best_val_mse = float("inf")
    running_loss = 0.0

    for epoch in range(EPOCHS):
        print(f"\n=== Epoch {epoch+1}/{EPOCHS} ===", flush=True)
        optimizer.zero_grad()

        for step, batch in enumerate(train_dl):
            loss = compute_loss(model, batch, visual_device) / GRAD_ACCUM
            loss.backward()
            running_loss += loss.item() * GRAD_ACCUM

            if (step + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % LOG_EVERY == 0:
                    avg = running_loss / (LOG_EVERY * GRAD_ACCUM)
                    running_loss = 0.0
                    lr_cur = scheduler.get_last_lr()[0]
                    print(f"  step={global_step}  mse={avg:.6f}  lr={lr_cur:.2e}",
                          flush=True)

                if global_step % SAVE_EVERY == 0:
                    val_mse = evaluate(model, val_dl, visual_device)
                    print(f"  [step {global_step}] val_mse={val_mse:.6f}", flush=True)
                    if val_mse < best_val_mse:
                        best_val_mse = val_mse
                        ckpt = OUT_DIR / "best_merger.pt"
                        torch.save(model.vjepa_adapter.merger.state_dict(), ckpt)
                        print(f"  Saved best merger → {ckpt}", flush=True)

        # End-of-epoch validation
        val_mse = evaluate(model, val_dl, visual_device)
        print(f"  [epoch {epoch+1}] val_mse={val_mse:.6f}", flush=True)
        ckpt = OUT_DIR / f"merger_epoch{epoch+1}.pt"
        torch.save(model.vjepa_adapter.merger.state_dict(), ckpt)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(model.vjepa_adapter.merger.state_dict(), OUT_DIR / "best_merger.pt")
            print("  New best! Saved.", flush=True)

    print(f"\nPhase 1 done. Best val_mse={best_val_mse:.6f}", flush=True)
    print(f"Merger checkpoint: {OUT_DIR / 'best_merger.pt'}", flush=True)


if __name__ == "__main__":
    main()
