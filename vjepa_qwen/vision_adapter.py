"""
VJepaVisionAdapter — wraps V-JEPA 2 ViT-H to produce image embeddings
for Qwen3-VL's LLM.

Pipeline:
  1. Repeat single image to 2 frames → (B, 2, 3, 256, 256)
  2. V-JEPA ViT-H encoder           → (B, 256, 1280)
  3. proj MLP: LayerNorm(1280) + Linear(1280→1280) + GELU + Linear(1280→4096) + LayerNorm(4096)
               double LayerNorm bounds output regardless of weight magnitude
  4. Flatten                         → (B*256, 4096)

spatial_merge_size=1 → Qwen inserts 256 image placeholder tokens per image.
proj MLP and LoRA co-learn jointly on the spatial task from scratch.
"""
import torch
import torch.nn as nn

N_PATCHES = 256      # 16×16 patches from V-JEPA at 256×256, patch_size=16
N_TOKENS  = N_PATCHES  # no merge: all 256 patches become LLM tokens
VJEPA_DIM = 1280


class VJepaVisionAdapter(nn.Module):
    """Drop-in replacement for Qwen3-VL's model.visual."""

    # spatial_merge_size=1 → no merging → 256 image tokens per image
    spatial_merge_size: int = 1

    def __init__(self, vjepa_model: nn.Module, out_dim: int = 4096):
        super().__init__()
        self.vjepa = vjepa_model
        # Two-layer MLP with input + output LayerNorm:
        #   LayerNorm(in)  — normalises V-JEPA features
        #   Linear         — random init std=0.02
        #   GELU
        #   Linear         — random init std=0.02
        #   LayerNorm(out) — always bounds output scale; gamma init=0.01 so
        #                    output norm ≈ 0.01*sqrt(4096) ≈ 0.64 at step 0,
        #                    grows gradually as training proceeds
        self.proj = nn.Sequential(
            nn.LayerNorm(VJEPA_DIM),
            nn.Linear(VJEPA_DIM, VJEPA_DIM),
            nn.GELU(),
            nn.Linear(VJEPA_DIM, out_dim),
            nn.LayerNorm(out_dim),
        )
        nn.init.normal_(self.proj[1].weight, std=0.02)
        nn.init.zeros_(self.proj[1].bias)
        nn.init.normal_(self.proj[3].weight, std=0.02)
        nn.init.zeros_(self.proj[3].bias)
        # Output LN: gamma=0.01 → tiny initial outputs; beta=0
        nn.init.constant_(self.proj[4].weight, 0.01)
        nn.init.zeros_(self.proj[4].bias)

    @property
    def dtype(self) -> torch.dtype:
        return self.proj[1].weight.dtype

    def forward(
        self,
        pixel_values: torch.Tensor,            # (B, 3, 256, 256) ImageNet-normalised
        grid_thw: torch.Tensor | None = None,  # ignored
        **kwargs,
    ) -> tuple[torch.Tensor, list]:
        B   = pixel_values.shape[0]
        dev = pixel_values.device

        # ── 1. Build 2-frame video tensor ────────────────────────────────────
        vid = pixel_values.unsqueeze(1).expand(-1, 2, -1, -1, -1).contiguous()

        # ── 2. V-JEPA encoder ─────────────────────────────────────────────────
        vjepa_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        with torch.autocast(device_type="cuda" if dev.type == "cuda" else "cpu",
                            dtype=torch.float16, enabled=(dev.type == "cuda")):
            out = self.vjepa(pixel_values_videos=vid.to(dtype=vjepa_dtype))
        feats = out.last_hidden_state.to(dtype=self.dtype)  # (B, 256, 1280)

        # ── 3. Linear projection ──────────────────────────────────────────────
        embeds = self.proj(feats)               # (B, 256, 4096)
        embeds = embeds.clamp(-50, 50)          # guard against rare overflow before float16 cast

        # ── 4. Flatten ────────────────────────────────────────────────────────
        return embeds.reshape(B * N_TOKENS, -1), []   # (B*256, 4096), no deepstack
