"""
Data collator for VJepaQwen3VL.

Each JSONL record has fields:
  image_rel_path, question, answer,
  target_object_1_translation_m, target_object_2_translation_m,
  target_vector_object_1_to_2_m, target_distance_m

The collator:
  1. Opens + resizes every image to 256×256 (V-JEPA fixed input size)
  2. Applies Qwen processor to get input_ids (text + image placeholder tokens)
     — uses the 256×256 image so image_grid_thw = [[1, 16, 16]] per image
  3. Separately applies ImageNet normalisation for V-JEPA  →  vjepa_pixel_values
  4. Builds padded batch tensors: input_ids, attention_mask, labels,
     vjepa_pixel_values, vjepa_image_grid_thw
  5. Labels: -100 for user turn tokens (incl. image), assistant tokens kept

IMAGE_SIZE = 256 matches facebook/vjepa2-vith-fpc64-256 (patch_size=16, 16×16 patches).
With Qwen spatial_merge_size=2 → 64 image tokens per image inserted into input_ids.
"""
from __future__ import annotations

import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageFile
from pathlib import Path

ImageFile.LOAD_TRUNCATED_IMAGES = True  # tolerate truncated JPEG/PNG files
from typing import Any

IMAGE_SIZE = 256   # V-JEPA fixed input resolution

# ImageNet stats for V-JEPA
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# image_grid_thw for a single 256×256 image with patch_size=16, temporal=1
# spatial_merge_size=1 → 1*16*16 = 256 image tokens per image
_GRID_THW_SINGLE = [1, 16, 16]   # T, H, W in patches


def _load_resize(path: Path | str) -> Image.Image:
    try:
        img = Image.open(path).convert("RGB")
        return img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    except Exception:
        return Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))


def _to_vjepa_tensor(img: Image.Image) -> torch.Tensor:
    """PIL → (3, 256, 256) ImageNet-normalised float32 tensor."""
    t = TF.to_tensor(img)   # (3, H, W) in [0,1]
    t = (t - _MEAN) / _STD
    return t


class VJepaCollator:
    """
    Args:
        processor    : Qwen3-VL processor (tokenizer + image processor)
        image_root   : project root (prepended to image_rel_path)
        max_length   : max sequence length for padding/truncation
        add_generation_prompt : passed to apply_chat_template
    """

    def __init__(
        self,
        processor,
        image_root: str | Path,
        max_length: int = 2048,
    ):
        self.processor   = processor
        self.image_root  = Path(image_root)
        self.max_length  = max_length
        # spatial_merge_size=1 → processor inserts 256 tokens per image
        if hasattr(processor, "image_processor"):
            processor.image_processor.merge_size = 1

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        # ── 1. Load & resize images ───────────────────────────────────────────
        images = []
        for row in batch:
            img_path = self.image_root / row["image_rel_path"]
            images.append(_load_resize(img_path))

        # ── 2. Build conversations and tokenise with Qwen processor ───────────
        # Each sample: user=[text + image], assistant=[answer]
        all_input_ids, all_labels, all_attn = [], [], []
        proc = self.processor

        for i, row in enumerate(batch):
            # Build user message with image placeholder
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": images[i]},
                        {"type": "text",  "text": row["question"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": row["answer"],
                },
            ]

            # Full prompt (user + assistant turn for training)
            full_text = proc.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )
            # User-only prompt (to identify label mask boundary)
            user_text = proc.apply_chat_template(
                conversation[:1], tokenize=False, add_generation_prompt=True
            )

            # Tokenise full sequence
            full_enc = proc(
                text=full_text,
                images=[images[i]],
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
            )
            user_enc = proc(
                text=user_text,
                images=[images[i]],
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
            )

            input_ids = full_enc["input_ids"][0]
            user_len  = user_enc["input_ids"].shape[1]

            # Labels: -100 for user part, actual ids for assistant part
            labels = input_ids.clone()
            labels[:user_len] = -100

            all_input_ids.append(input_ids)
            all_labels.append(labels)
            all_attn.append(full_enc["attention_mask"][0])

        # ── 3. Pad to same length within batch ────────────────────────────────
        pad_id = proc.tokenizer.pad_token_id or 0
        max_len = max(t.shape[0] for t in all_input_ids)
        max_len = min(max_len, self.max_length)

        input_ids_pad, labels_pad, attn_pad = [], [], []
        for ids, lbls, attn in zip(all_input_ids, all_labels, all_attn):
            pad = max_len - ids.shape[0]
            if pad > 0:
                ids  = torch.cat([ids,  torch.full((pad,), pad_id, dtype=ids.dtype)])
                lbls = torch.cat([lbls, torch.full((pad,), -100,   dtype=lbls.dtype)])
                attn = torch.cat([attn, torch.zeros(pad, dtype=attn.dtype)])
            else:
                ids  = ids[:max_len]
                lbls = lbls[:max_len]
                attn = attn[:max_len]
            input_ids_pad.append(ids)
            labels_pad.append(lbls)
            attn_pad.append(attn)

        # ── 4. V-JEPA tensors (ImageNet-normalised) ───────────────────────────
        vjepa_pv = torch.stack([_to_vjepa_tensor(img) for img in images])  # (B,3,256,256)

        # image_grid_thw: [[1,16,16]] for each image in batch
        B = len(batch)
        vjepa_grid = torch.tensor(
            [_GRID_THW_SINGLE] * B, dtype=torch.long
        )  # (B, 3)

        return {
            "input_ids":           torch.stack(input_ids_pad),
            "attention_mask":      torch.stack(attn_pad),
            "labels":              torch.stack(labels_pad),
            "vjepa_pixel_values":  vjepa_pv,
            "vjepa_image_grid_thw": vjepa_grid,
        }
