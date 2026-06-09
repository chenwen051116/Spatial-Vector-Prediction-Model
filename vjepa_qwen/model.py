"""
VJepaQwen3VL — Qwen3-VL with V-JEPA 2 as the vision encoder.

Inherits from Qwen3VLForConditionalGeneration and overrides forward()
to route image features through VJepaVisionAdapter instead of model.visual.

The key override:
  forward(..., vjepa_pixel_values, vjepa_image_grid_thw)
    1. Compute image embeddings via vjepa_adapter
    2. Inject into inputs_embeds at image placeholder positions
    3. Pre-compute position_ids using vjepa_image_grid_thw
    4. Delegate to super().forward() with inputs_embeds + position_ids
       (pixel_values=None, so Qwen's visual branch is bypassed)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
)

from .vision_adapter import VJepaVisionAdapter, N_TOKENS


class VJepaQwen3VL(Qwen3VLForConditionalGeneration):
    """Qwen3-VL with V-JEPA 2 vision encoder."""

    def __init__(self, config, vjepa_model: nn.Module | None = None):
        super().__init__(config)
        out_dim = config.vision_config.out_hidden_size   # 4096 for 8B
        self.vjepa_adapter = (
            VJepaVisionAdapter(vjepa_model, out_dim=out_dim)
            if vjepa_model is not None else None
        )

    @classmethod
    def from_pretrained_with_vjepa(
        cls,
        model_id: str,
        vjepa_model: nn.Module,
        **hf_kwargs,
    ) -> "VJepaQwen3VL":
        """
        Load a pre-quantized Qwen3-VL checkpoint and attach the V-JEPA adapter.
        Avoids the weight-copy problem by changing __class__ of the loaded model.
        """
        base = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **hf_kwargs)
        # Promote the instance to VJepaQwen3VL (safe: same memory layout)
        base.__class__ = cls
        out_dim = base.config.vision_config.out_hidden_size
        base.vjepa_adapter = VJepaVisionAdapter(vjepa_model, out_dim=out_dim)
        # Patch spatial_merge_size on the original visual module so that
        # get_rope_index (which reads self.model.visual.spatial_merge_size)
        # uses the same value as VJepaVisionAdapter.spatial_merge_size.
        base.model.visual.spatial_merge_size = VJepaVisionAdapter.spatial_merge_size
        base.config.vision_config.spatial_merge_size = VJepaVisionAdapter.spatial_merge_size
        return base

    # ------------------------------------------------------------------
    # Main forward override
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids:              torch.LongTensor  | None = None,
        attention_mask:         torch.Tensor      | None = None,
        position_ids:           torch.LongTensor  | None = None,
        past_key_values=None,
        inputs_embeds:          torch.FloatTensor | None = None,
        pixel_values:           torch.Tensor      | None = None,
        pixel_values_videos:    torch.FloatTensor | None = None,
        image_grid_thw:         torch.LongTensor  | None = None,
        video_grid_thw:         torch.LongTensor  | None = None,
        cache_position:         torch.LongTensor  | None = None,
        # V-JEPA specific
        vjepa_pixel_values:     torch.Tensor      | None = None,
        vjepa_image_grid_thw:   torch.LongTensor  | None = None,
        **kwargs,
    ):
        # Decode steps (KV-cache active): input_ids is just the last generated token,
        # no image tokens → skip V-JEPA and run text-only forward.
        has_image_tokens = (
            vjepa_pixel_values is not None
            and input_ids is not None
            and (input_ids == self.config.image_token_id).any()
        )

        if not has_image_tokens:
            # Either no V-JEPA images provided, or decode step with no image tokens
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                cache_position=cache_position,
                **kwargs,
            )

        # ── Step 1: V-JEPA image embeddings ──────────────────────────────────
        # vjepa_pixel_values: (B, 3, 256, 256)
        vjepa_pv = vjepa_pixel_values.to(self.vjepa_adapter.dtype)
        image_embeds_flat, _ = self.vjepa_adapter(vjepa_pv)
        # image_embeds_flat: (B * N_TOKENS, out_dim) = (B*64, 4096)
        image_embeds_flat = image_embeds_flat.to(
            device=input_ids.device,
            dtype=self.get_input_embeddings().weight.dtype,
        )

        # ── Step 2: Token embeddings + inject image patches ──────────────────
        tok_embeds = self.get_input_embeddings()(input_ids)   # (B, L, 4096)

        # get_placeholder_mask and get_rope_index live on self.model (Qwen3VLModel),
        # not on self (Qwen3VLForConditionalGeneration).
        image_mask, _ = self.model.get_placeholder_mask(
            input_ids,
            inputs_embeds=tok_embeds,
            image_features=image_embeds_flat,
        )
        tok_embeds = tok_embeds.masked_scatter(image_mask, image_embeds_flat)
        # tok_embeds now has V-JEPA patches at image placeholder positions

        # ── Step 3: Pre-compute position_ids (RoPE) with vjepa_image_grid_thw
        # This avoids get_rope_index being called with input_ids=None inside super
        if position_ids is None:
            attn_mask_for_rope = attention_mask
            if attn_mask_for_rope is not None and attn_mask_for_rope.ndim == 4:
                attn_mask_for_rope = torch.diagonal(
                    attn_mask_for_rope[:, 0], dim1=1, dim2=2
                )
                if attn_mask_for_rope.dtype.is_floating_point:
                    attn_mask_for_rope = (
                        1.0 - attn_mask_for_rope / torch.finfo(attn_mask_for_rope.dtype).min
                    ).int()

            position_ids, rope_deltas = self.model.get_rope_index(
                input_ids,
                vjepa_image_grid_thw,   # [[1,16,16]] per image
                None,                   # no videos
                attention_mask=attn_mask_for_rope,
            )
            self.model.rope_deltas = rope_deltas

        # ── Step 4: Delegate to Qwen LLM (no pixel_values) ───────────────────
        return super().forward(
            input_ids=None,               # embeddings already computed
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=tok_embeds,
            pixel_values=None,            # V-JEPA handled above
            pixel_values_videos=None,
            image_grid_thw=vjepa_image_grid_thw,   # used for any remaining rope checks
            video_grid_thw=None,
            cache_position=cache_position,
            **kwargs,
        )
