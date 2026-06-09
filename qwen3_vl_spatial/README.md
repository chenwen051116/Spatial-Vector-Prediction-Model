# Train the spatial-vector VLM (Qwen3-VL-8B)

This is the **main model**: a LoRA fine-tune of `Qwen3-VL-8B-Instruct` (via Unsloth + TRL) that
takes an image + two object names and outputs the JSON spatial prediction. The v6 configuration
reaches **1.96 cm** mean vector L2 on real validation (vs 49.35 cm zero-shot).

| File | Purpose |
|------|---------|
| `train_qwen3_vl_spatial_nocs.py` | main SFT trainer (argparse CLI) |
| `infer_qwen3_vl_spatial.py` | run a trained adapter on new images |
| `eval_generic_jsonl.py` | score predictions on any JSONL |
| `compare_evaluations.py` | tabulate metrics across model versions |
| `prepare_combined_nocs_data.py` | helper for the earlier combined BOP+NOCS mix |
| `web_app_v2.py`, `templates/` | a simple inference web app |

## Prerequisites

- An NVIDIA GPU. 4-bit loading fits a single 24 GB+ card; the full v6 run used one A100 80 GB
  (~97.6 h for 2 epochs).
- Install the GPU stack from the repo-root `requirements.txt` (install a CUDA `torch` first).
- A training set built per [`../data_processing/README.md`](../data_processing/README.md)
  (`data_v6/train.jsonl`, `val.jsonl`).

## Train (reproduce v6)

```bash
python train_qwen3_vl_spatial_nocs.py \
    --train-jsonl ../data_processing/data_v6/train.jsonl \
    --val-jsonl   ../data_processing/data_v6/val.jsonl \
    --model-name unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit --load-in-4bit \
    --lora-r 32 --lora-alpha 64 --lora-dropout 0.0 \
    --finetune-language-layers True --finetune-attention-modules True \
    --finetune-mlp-modules True --finetune-vision-layers False \
    --num-train-epochs 2 \
    --per-device-train-batch-size 4 --gradient-accumulation-steps 8 \
    --learning-rate 2e-4 --lr-scheduler-type cosine --warmup-steps 50 \
    --max-length 2048 --seed 3407 \
    --output-dir runs/v6
```

The LoRA adapter is written to `runs/v6/adapter/`. Run
`python train_qwen3_vl_spatial_nocs.py --help` for the complete flag list (eval/save cadence,
sample limits, optimizer, etc.).

> **Earlier versions:** v5 used the same recipe on ~100k *synthetic* pairs (13.74 cm); v6's gain
> comes from training on *real* images only. To reproduce v5, build a synthetic mix in
> data_processing and point `--train-jsonl` at it.

## Inference

```bash
python infer_qwen3_vl_spatial.py \
    --model-path runs/v6/adapter \
    --image-path path/to/img.jpg \
    --question 'What is the spatial vector from "master chef can" to "tuna fish can" in camera space? Return JSON only with keys: object_1_name, object_2_name, object_1_translation_m, object_2_translation_m, vector_object_1_to_2_m, distance_m.' \
    --load-in-4bit
```

Run `python infer_qwen3_vl_spatial.py --help` for all flags (`--max-new-tokens`, `--do-sample`,
`--temperature`, `--top-p`).

## Model weights

No weights are committed to this repo. The trained v6 adapter is ~408 MB (over GitHub's 100 MB
per-file limit), so either:

- **reproduce it** with the command above, or
- **host it externally** (Hugging Face Hub or a GitHub Release) and download it into
  `runs/v6/adapter/`.

The correction MLP that sits on top of this model is trained separately —
see [`../correction_mlp/README.md`](../correction_mlp/README.md).
