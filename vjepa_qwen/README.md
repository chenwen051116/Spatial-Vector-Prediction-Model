# V-JEPA vision-encoder experiment

A controlled experiment that **replaces** the Qwen3-VL ViT with a V-JEPA 2 ViT-H encoder
(masked-video pretraining), hypothesising stronger 3D geometric priors. It **under-performed**
the plain LoRA model — **6.83 cm** vs **1.96 cm** mean vector L2 — because the Phase-1 feature
alignment could not match Qwen's contrastively pre-trained ViT. Kept here for completeness and
reproducibility.

| File | Purpose |
|------|---------|
| `vision_adapter.py` | `VJepaVisionAdapter` replacing `model.model.visual` (2×2 spatial merge + MLP merger) |
| `model.py` | assembled V-JEPA + Qwen model |
| `collator.py` | data collator (single image → 2-frame pseudo-video) |
| `train_phase1.py` | Phase 1 — freeze LLM, train merger + V-JEPA |
| `train_phase1_proj.py` | Phase 1 variant — train projection only |
| `train_phase2.py` | Phase 2 — freeze V-JEPA, add LoRA to the LLM |
| `eval.py` | evaluate the V-JEPA + Qwen model |

## Run

```bash
# Phase 1: align V-JEPA features to the Qwen embedding space
python train_phase1.py

# Phase 2: LoRA fine-tune the LLM on top of the frozen V-JEPA encoder
python train_phase2.py

# evaluate
python eval.py
```

Requires the same GPU stack as training plus `timm` (for the V-JEPA 2 ViT-H backbone,
`facebook/vjepa2-vith-fpc64-256`). Paths resolve repo-relative via the `PROJECT` constant at the
top of each script — edit it to point at your data / weights. Checkpoints (~1.7 GB total) are not
committed.
