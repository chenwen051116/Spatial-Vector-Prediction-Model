# Spatial Vector Prediction from Monocular Images

Predict the **metric 3D spatial vector between two named objects** in a single RGB image,
using a fine-tuned vision–language model (Qwen3-VL-8B-Instruct) plus a lightweight
correction MLP.

> **Headline result (500 real validation images, mean vector L2):**
> Base zero-shot **49.35 cm** → v5 synthetic FT **13.74 cm** → v6 real FT **1.96 cm** → v6 + MLP **1.42 cm**
> (a 97 % reduction over the baseline).

Given an image `I` and two object names `A`, `B`, the model outputs JSON with each object's
camera-frame translation `p1, p2` (metres), the vector `v = p2 − p1`, and the distance `d = ‖v‖`.

---

## What's in this repo (and what isn't)

This is a **code-only** repository. The multi-terabyte BOP datasets, the generated `*.jsonl`
training files, model checkpoints (`*.pt`, LoRA adapters), and run logs are **not** included —
they are reproducible from the scripts here. See [Quick start](#quick-start) to regenerate them.

Every component directory has its **own README** with step-by-step instructions:

```
spatial-vector-prediction/
├── data_processing/   # BOP datasets → training JSONL          → data_processing/README.md
│   ├── process_bop.py         ★ unified BOP → spatial-vector JSONL converter
│   ├── build_training_set.py  mix/sample per-dataset JSONLs into train/val
│   ├── validate_jsonl.py      sanity-check generated JSONL
│   ├── object_names.json      obj_id → human name maps for 8 datasets
│   └── legacy/                original per-dataset expand_*/convert_* scripts (reference)
├── qwen3_vl_spatial/  # train + infer the VLM (the main model) → qwen3_vl_spatial/README.md
├── correction_mlp/    # CorrectionMLPWithConfidence head        → correction_mlp/README.md
├── vjepa_qwen/        # V-JEPA 2 encoder experiment             → vjepa_qwen/README.md
├── evaluation/        # eval harnesses + plotting               → evaluation/README.md
├── demo/              # Flask portals + AprilTag tooling        → demo/README.md
├── requirements.txt
└── README.md          # ← you are here
```

### Where are the data and model weights?

Neither is committed — both are large and fully reproducible from the code here:

- **Training data** — the BOP source images are multi-terabyte and the generated `*.jsonl` files
  are hundreds of MB; regenerate them from the public datasets with
  [`data_processing/`](data_processing/README.md).
- **Model weights** — the v6 LoRA adapter is ~408 MB (over GitHub's 100 MB per-file limit) and
  the correction MLP is ~10 MB. Reproduce them with
  [`qwen3_vl_spatial/`](qwen3_vl_spatial/README.md) and
  [`correction_mlp/`](correction_mlp/README.md), or host the adapter externally (Hugging Face Hub
  / a GitHub Release) and point the scripts at it.

Scripts resolve all paths **relative to the repo root** (a `PROJECT` constant), so the layout
works out-of-the-box once you place data/weights in the documented locations.

---

## Setup

Python 3.10+ and an NVIDIA GPU are recommended (the VLM trains/infers in 4-bit on a single
24 GB+ card; the A100 was used for the full runs).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`data_processing/` (process / mix / validate) uses **only the Python standard library** — no
heavy deps needed just to build datasets. The training, correction-MLP, and demo stages need
the GPU stack in `requirements.txt` (PyTorch, Unsloth, TRL, transformers, …).

**Run scripts from the repo root** so cross-package imports (e.g. `from correction_mlp...`)
resolve:

```bash
export SVP_DATA=/your/dataset/root      # where extracted BOP datasets live (default: ./datasets)
PYTHONPATH=. python evaluation/eval_v6.py
```

---

## Quick start

### 1. Get the BOP datasets

Download the datasets you want from the **BOP benchmark** (<https://bop.felk.cvut.cz/datasets/>)
or the Hugging Face mirror (`bop-benchmark/<name>`), and extract each to its own folder, e.g.
`/data/ycbv_bop/extracted`. The expected per-dataset layout:

```
<bop_root>/<split>/<scene>/scene_gt.json   scene_camera.json   rgb/000000.png
```

This project's final **v6** model uses only the real photographs from **YCBV** and **HouseCAT6D**.
Object-name maps for `ycbv, lm, hb, tless, hope, handal, hot3d, housecat6d` ship in
`data_processing/object_names.json`.

### 2. Process a dataset into JSONL

```bash
cd data_processing
python process_bop.py --dataset ycbv \
    --bop-root /data/ycbv_bop/extracted --split test \
    --out out/ycbv_full.jsonl

python process_bop.py --dataset housecat6d \
    --bop-root /data/housecat6d --split "" \
    --out out/housecat6d_full.jsonl
```

For each image, `process_bop.py` keeps objects that appear **exactly once** (no naming
ambiguity) with **positive depth**, then emits all cross-name pairs. Useful flags:

| flag | purpose |
|------|---------|
| `--split train_pbr\|train_real\|test` | which subdir to scan (empty = scan `--bop-root` directly) |
| `--names my_names.json` | override obj_id → name map for a new dataset |
| `--unit-scale 1.0` | for datasets that store metres not mm (e.g. **HOT3D**) |
| `--max-pairs-per-image N` | cap pairs per image |
| `--image-prefix NAME` | prepend a prefix to `image_rel_path` (match your trainer's image root) |

> The original dataset-specific scripts (including the resumable multi-part download/extract
> logic) live in `data_processing/legacy/` for reference.

### 3. Build a train/val mix

```bash
# reproduce the v6 real-only mix (97k train)
python build_training_set.py --out-dir data_v6 --seed 3407 \
    --source ycbv:out/ycbv_full.jsonl:60000:800 \
    --source housecat6d:out/housecat6d_full.jsonl:37000:500
```

### 4. Validate (recommended)

```bash
python validate_jsonl.py data_v6/train.jsonl data_v6/val.jsonl
# add --image-root /data to also check that every referenced image exists on disk
```

---

## Train the VLM

```bash
cd qwen3_vl_spatial
python train_qwen3_vl_spatial_nocs.py \
    --train-jsonl ../data_processing/data_v6/train.jsonl \
    --val-jsonl   ../data_processing/data_v6/val.jsonl \
    --model-name unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit \
    --load-in-4bit \
    --lora-r 32 --lora-alpha 64 --lora-dropout 0.0 \
    --num-train-epochs 2 --per-device-train-batch-size 4 \
    --gradient-accumulation-steps 8 \
    --learning-rate 2e-4 --lr-scheduler-type cosine --warmup-steps 50 \
    --max-length 2048 --output-dir runs/v6
```

Run `python train_qwen3_vl_spatial_nocs.py --help` for the full flag list (vision/attention/MLP
layer freezing, eval/save cadence, sample limits, etc.).

---

## Correction MLP (`CorrectionMLPWithConfidence`)

A small network on the LLM's last-layer hidden states that refines the 10 numeric outputs and
emits a calibrated confidence (Spearman r = −0.93 with true error). Reduces mean vector L2 by a
further ~35 %.

```bash
cd correction_mlp
python collect_data_v6.py     # collect (hidden_state, gt, pred) triples via a forward hook
python train_v6.py            # train the correction + confidence heads
python eval_v6.py             # evaluate on the held-out real validation set
python eval_center_aligned.py # error decomposition: direction vs absolute-depth bias
```

---

## V-JEPA experiment (optional)

`vjepa_qwen/` swaps the Qwen3-VL ViT for a V-JEPA 2 ViT-H encoder (two-phase training). It
**underperformed** the plain LoRA model (6.83 cm vs 1.96 cm) — see the report. Entry points:
`train_phase1.py`, `train_phase2.py`, `eval.py`.

---

## Evaluation & demo

```bash
# evaluation harnesses
python evaluation/eval_v6.py            # v6 on the real validation set
python evaluation/eval_quick_ood.py     # out-of-distribution (synthetic BOP)

# interactive Flask portals (full pipeline: v6 → MLP → optional z-anchor → vector overlay)
python demo/demo_apriltag_portal.py     # AprilTag (tag36h11) metric reference frame
python demo/demo_v6_portal.py           # no tag; click to set the vector anchor
```

---

## Output / training schema

Each JSONL row carries the prompt, the JSON answer string, and parsed target fields:

```json
{
  "image_rel_path": "test/000048/rgb/000001.png",
  "object_1_name": "master chef can",
  "object_2_name": "tuna fish can",
  "target_object_1_translation_m": [-0.112, 0.034, 0.681],
  "target_object_2_translation_m": [ 0.043, -0.019, 0.712],
  "target_vector_object_1_to_2_m": [ 0.155, -0.053, 0.031],
  "target_distance_m": 0.168,
  "question": "What is the spatial vector from ... Return JSON only with keys: ...",
  "answer": "{\"object_1_name\": ...}",
  "camera_K": [600, 0, 320, 0, 600, 240, 0, 0, 1]
}
```

Camera convention: `x` = right, `y` = down, `z` = depth (away from camera); units in metres.

---

## Citation

If you use this code, please cite the project report:

```bibtex
@techreport{chen2026spatialvector,
  title  = {Spatial Vector Prediction from Monocular Images:
            From Classical Stereo Vision to Fine-Tuned Vision--Language Models},
  author = {Chen, Taven},
  year   = {2026},
  note   = {End-of-term project report}
}
```

## License

MIT — see [LICENSE](LICENSE). Note that the third-party datasets (BOP) and base model
(Qwen3-VL) carry their own licenses; comply with those when downloading and training.
