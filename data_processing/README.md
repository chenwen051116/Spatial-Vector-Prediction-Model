# Data processing

Turn raw BOP 6D-pose datasets into the spatial-vector training format used by this project.

> **Is the training data in this repo?** **No.** The source images are multi-terabyte BOP
> datasets and the generated `*.jsonl` files are hundreds of MB each — none of that is committed.
> This directory contains everything needed to **reproduce all of it** from the public datasets.
> Nothing here downloads automatically; you choose what to fetch.

## Pipeline at a glance

```
BOP dataset (download)  ──►  process_bop.py  ──►  <dataset>_full.jsonl
                                                        │
                          build_training_set.py  ◄──────┘  (mix several datasets)
                                   │
                                   ▼
                          train.jsonl / val.jsonl  ──►  validate_jsonl.py
```

| File | Purpose |
|------|---------|
| `process_bop.py` | **unified** BOP → JSONL converter (one program, any dataset) |
| `build_training_set.py` | reservoir-sample + mix per-dataset JSONLs into `train.jsonl`/`val.jsonl` |
| `validate_jsonl.py` | sanity-check generated JSONL (consistency, ranges, missing images) |
| `object_names.json` | `obj_id → human name` maps for 8 datasets |
| `legacy/` | the original per-dataset `expand_*`/`convert_*` scripts — **archival reference only** (resumable multi-part downloaders, ZIP64 extractor); their paths are placeholders (`/path/to/...`) you must edit before running |

> **Where do datasets live?** The evaluation/demo scripts look for data under `$SVP_DATA`
> (default `<repo>/datasets`). Set `export SVP_DATA=/your/data/root` once, or place/symlink the
> extracted datasets under `datasets/`.

## 1. Download the datasets

All nine datasets are public. The final **v6** model uses only the **real** ones (YCBV, HouseCAT6D).

| Dataset | Type | Source |
|---------|------|--------|
| YCBV | real | BOP: <https://bop.felk.cvut.cz/datasets/> · HF mirror `bop-benchmark/ycbv` |
| HouseCAT6D | real | Project page: <https://sites.google.com/view/housecat6d> |
| LM / LM-O | synth/real | `bop-benchmark/lm`, `bop-benchmark/lmo` |
| T-LESS | synth | `bop-benchmark/tless` |
| HB | synth | `bop-benchmark/hb` |
| HOPE | synth | `bop-benchmark/hope` |
| HANDAL | synth | `bop-benchmark/handal` |
| HOT3D | synth | `bop-benchmark/hot3d` (stores metres, not mm — see `--unit-scale`) |
| NOCS | real | <https://github.com/hughw19/NOCS_CVPR2019> |

Extract each to its own folder with the standard BOP layout:

```
<bop_root>/<split>/<scene>/scene_gt.json   scene_camera.json   rgb/000000.png
```

> HOPE, HANDAL, and HOT3D ship as **multi-part ZIP archives** that `unzip` cannot open. The
> `legacy/expand_hope.py`, `expand_handal.py`, `expand_hot3d.py` scripts include a ZIP64
> extractor (offset-sorted for a 14× speedup) and resumable chunked downloaders — use them if you
> hit that.

## 2. Convert a dataset to JSONL

```bash
python process_bop.py --dataset ycbv \
    --bop-root /data/ycbv_bop/extracted --split test \
    --out out/ycbv_full.jsonl

python process_bop.py --dataset housecat6d \
    --bop-root /data/housecat6d --split "" \
    --out out/housecat6d_full.jsonl

# HOT3D stores translations in metres, not millimetres:
python process_bop.py --dataset hot3d \
    --bop-root /data/hot3d_bop --split train_pbr --unit-scale 1.0 \
    --out out/hot3d_full.jsonl
```

For every image, only objects appearing **exactly once** (no naming ambiguity) with **positive
depth** are kept; all cross-name pairs are emitted. Run `python process_bop.py --help` for every
flag (`--names`, `--max-pairs-per-image`, `--image-prefix`, `--allow-negative-z`, …).

**New dataset?** Add its `obj_id → name` map to `object_names.json`, pass one with
`--names my_names.json`, or rely on a `models_info.json` that carries names.

## 3. Build the train/val mix

```bash
# v6 real-only mix (≈97k train / 1.3k val)
python build_training_set.py --out-dir data_v6 --seed 3407 \
    --source ycbv:out/ycbv_full.jsonl:60000:800 \
    --source housecat6d:out/housecat6d_full.jsonl:37000:500
```

Or pass a JSON mix file with `--mix mix.json`. Sampling is streamed (reservoir), so multi-GB
inputs never load into memory.

## 4. Validate

```bash
python validate_jsonl.py data_v6/train.jsonl data_v6/val.jsonl
# also confirm every referenced image exists under a root:
python validate_jsonl.py data_v6/train.jsonl --image-root /data
```

Once `data_v6/train.jsonl` and `val.jsonl` exist, continue with
[`../qwen3_vl_spatial/README.md`](../qwen3_vl_spatial/README.md) to train the model.
