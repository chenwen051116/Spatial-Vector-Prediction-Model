# Correction MLP (`CorrectionMLPWithConfidence`)

A lightweight head that reads the VLM's **last-layer hidden states** at the 10 numeric output
positions, refines the predicted values, and emits a **calibrated confidence** score. On top of
the v6 model it cuts mean vector L2 by a further ~35 % (1.96 → ~1.42 cm) and the confidence
correlates with true error at Spearman r = −0.93.

| File | Purpose |
|------|---------|
| `model.py` | `CorrectionMLPWithConfidence` (correction head + confidence head) |
| `value_mlp.py` | simpler variant that corrects the 10 output *values* directly |
| `collect_data_v6.py` | collect `(hidden_state, gt, pred)` triples via a forward hook |
| `train_v6.py` | train the correction + confidence heads |
| `eval_v6.py` | evaluate on the real validation set |
| `eval_center_aligned.py` | error decomposition: direction vs absolute-depth bias |
| `infer_v6.py` | apply the trained MLP at inference time |
| `collect_data.py` / `train.py` / `eval.py` | earlier (pre-v6) versions |
| `collect_value_pairs.py` / `train_value_mlp.py` | value-MLP pipeline |

## Prerequisites

- A trained v6 adapter from [`../qwen3_vl_spatial/README.md`](../qwen3_vl_spatial/README.md)
  (default path: `qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter`).
- The real validation JSONL used for collection/eval.

Paths default to repo-relative locations via a `PROJECT` constant at the top of each script (and
`--adapter` / `--mlp-dir` flags on the eval scripts). Edit the constant or pass the flags to point
at your own locations.

## Workflow

```bash
# 1. collect hidden-state / ground-truth / prediction triples (uses a forward hook on layers[-1])
python collect_data_v6.py

# 2. train the correction + confidence heads  ->  checkpoints_v6/best.pt + norm_stats.json
python train_v6.py

# 3. evaluate on the held-out real validation set
python eval_v6.py --adapter ../qwen3_vl_spatial/runs/v6/adapter --mlp-dir checkpoints_v6

# 4. (analysis) decompose error into directional vs absolute-depth components
python eval_center_aligned.py
```

> **Why a forward hook?** Unsloth silently ignores `output_hidden_states=True` during
> `generate()`, so the collectors register a hook on the last transformer layer to capture the
> hidden state at each generated numeric token.

The trained MLP checkpoint is ~10 MB. It is **not** committed here; reproduce it with the steps
above, or host it and drop `best.pt` + `norm_stats.json` into `checkpoints_v6/`.
