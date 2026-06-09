# Evaluation

Scoring harnesses for the spatial-vector models. Metrics: **vector L2** (relative
direction+magnitude error), **distance MAE** (scalar depth), and **all-10 RMSE**. All report
mean / median / p90 and a parse-success rate.

Each script resolves paths repo-relative via a `PROJECT` constant at the top (the repo root), and
looks for datasets under `$SVP_DATA` (default `<repo>/datasets`). Set
`export SVP_DATA=/your/data/root`, or edit the constants near the top of a script, to point at
your trained weights and validation JSONL.

| Script | Evaluates |
|--------|-----------|
| `eval_v6.py` | v6 model on the real validation set (in-distribution) |
| `eval_quick_ood.py` | v6 on synthetic BOP (out-of-distribution) |
| `eval_v6_lmo_ood.py` | v6 on LM-O real OOD |
| `eval_v6_virtual.py` | v6 with virtual-camera augmentation |
| `eval_v5_realval.py`, `eval_v4_realval.py`, `eval_v3v4_realval.py` | earlier versions on real val |
| `eval_base_zeroshot.py`, `eval_base_v6val.py`, `eval_base_model_cot.py`, `eval_base_on_train.py` | base (no-FT) baselines |
| `eval_nocs_500.py`, `eval_nocs_ood.py` | NOCS evaluations |
| `eval_ycbv_all_models.py` | all model versions on YCBV |
| `eval_then_collect.py` | evaluate, then collect MLP training data in one pass |
| `plot_ycbv_l2_dist.py`, `plot_ycbv_scatter_sorted.py` | error-distribution plots |

## Example

```bash
# v6 in-distribution vs out-of-distribution
python eval_v6.py
python eval_quick_ood.py
```

Most scripts take `--help`; where they don't, the configurable paths are constants at the top of
the file. Headline numbers and figures are summarised in the project report.
