#!/usr/bin/env python3
"""
Center-alignment analysis for v6 spatial predictions.

For each sample:
  shift = (gt_obj1 + gt_obj2)/2  −  (pred_obj1 + pred_obj2)/2
  aligned_obj1 = pred_obj1 + shift
  aligned_obj2 = pred_obj2 + shift

The derived vector (obj2 − obj1) is identical before and after the shift, so
center-alignment only removes the absolute-position offset and leaves the
vector direction + magnitude intact.

Columns in the results table
  Raw          → as-predicted by the model (vec indices 6-8 from stored pred)
  Raw+align    → derived vec after center-aligning the position predictions
  MLP          → after CorrectionMLPWithConfidence (if available)
  MLP+align    → MLP corrected, then center-aligned

Usage:
    python correction_mlp/eval_center_aligned.py
    python correction_mlp/eval_center_aligned.py --no-mlp
    python correction_mlp/eval_center_aligned.py --max-samples 2000
"""
from __future__ import annotations
import sys, json, argparse
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "correction_mlp"))


# ── helpers ───────────────────────────────────────────────────────────────────

def center_align(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    Shift pred obj1/obj2 so their midpoint matches the GT midpoint.
    Derived vector (indices 6-8) and distance (index 9) are recomputed.

    pred, gt : (N, 10)  — [obj1_xyz, obj2_xyz, vec_xyz, dist]
    Returns  : (N, 10)  center-aligned predictions
    """
    shift     = ((gt[:, 0:3] + gt[:, 3:6]) - (pred[:, 0:3] + pred[:, 3:6])) / 2
    al        = pred.clone()
    al[:, 0:3] = pred[:, 0:3] + shift
    al[:, 3:6] = pred[:, 3:6] + shift
    dvec       = al[:, 3:6] - al[:, 0:3]
    al[:, 6:9] = dvec
    al[:, 9]   = dvec.norm(dim=1)
    return al


def vec_l2(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-sample L2 of the vector error (indices 6-8). Shape: (N,)."""
    return (pred[:, 6:9] - gt[:, 6:9]).norm(dim=1)


def dist_mae(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-sample absolute distance error (index 9). Shape: (N,)."""
    return (pred[:, 9] - gt[:, 9]).abs()


def obj_pos_rmse(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-sample mean of obj1-error and obj2-error (L2). Shape: (N,)."""
    e1 = (pred[:, 0:3] - gt[:, 0:3]).norm(dim=1)
    e2 = (pred[:, 3:6] - gt[:, 3:6]).norm(dim=1)
    return (e1 + e2) / 2


def pct(t):
    a = t.numpy() * 100
    return (float(np.mean(a)), float(np.median(a)), float(np.percentile(a, 90)))


# ── parse args ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path,
                   default=PROJECT / "correction_mlp/data/v6_hidden_states.pt",
                   help="Saved hidden-states dataset (.pt)")
    p.add_argument("--mlp-dir", type=Path,
                   default=PROJECT / "correction_mlp/checkpoints_v6",
                   help="Directory containing best.pt and norm_stats.json")
    p.add_argument("--output", type=Path,
                   default=PROJECT / "correction_mlp/eval_results_center_aligned",
                   help="Directory to write results and plots")
    p.add_argument("--no-mlp",  action="store_true", help="Skip MLP correction")
    p.add_argument("--max-samples", type=int, default=None,
                   help="Cap number of samples (randomly sampled)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    # ── load data ──────────────────────────────────────────────────────────────
    print(f"Loading {args.data} …")
    data     = torch.load(args.data, map_location="cpu")
    gt_all   = data["gt_values"].float()      # (N, 10)
    pred_all = data["pred_values"].float()    # (N, 10)
    hs_all   = data["hidden_states"].float()  # (N, 10, hidden)

    N = gt_all.shape[0]
    if args.max_samples and N > args.max_samples:
        idx      = torch.randperm(N)[:args.max_samples]
        gt_all   = gt_all[idx]
        pred_all = pred_all[idx]
        hs_all   = hs_all[idx]
        N        = gt_all.shape[0]

    print(f"Samples : {N}")

    # ── center-align raw predictions ──────────────────────────────────────────
    aligned_all = center_align(pred_all, gt_all)

    # ── MLP correction ────────────────────────────────────────────────────────
    corr_all = corr_al_all = None

    if not args.no_mlp:
        ckpt_path = args.mlp_dir / "best.pt"
        norm_path = args.mlp_dir / "norm_stats.json"
        if ckpt_path.exists() and norm_path.exists():
            print(f"Applying MLP from {args.mlp_dir} …")
            from model import CorrectionMLPWithConfidence
            norm = json.loads(norm_path.read_text())
            mu   = torch.tensor(norm["mean"], dtype=torch.float32)
            sd   = torch.tensor(norm["std"],  dtype=torch.float32)

            state  = torch.load(ckpt_path, map_location="cpu")
            sd_    = state.get("model_state", state)
            pos_d  = sd_["pos_embed.weight"].shape[1]
            hid_d  = sd_["proj.weight"].shape[1] - pos_d
            mlp    = CorrectionMLPWithConfidence(hidden_dim=hid_d)
            mlp.load_state_dict(sd_, strict=False)
            mlp.eval()

            parts = []
            BS    = 256
            with torch.no_grad():
                for s in range(0, N, BS):
                    cn, _ = mlp(hs_all[s:s+BS])
                    parts.append(cn * sd + mu)
            corr_all    = torch.cat(parts, dim=0)        # (N, 10)
            corr_al_all = center_align(corr_all, gt_all) # (N, 10)
            print(f"  MLP applied to {N} samples.")
        else:
            print(f"  No MLP checkpoint at {ckpt_path}; skipping.")

    # ── compute all error tensors ─────────────────────────────────────────────
    raw_vl2  = vec_l2(pred_all,    gt_all)   # original model vec error
    al_vl2   = vec_l2(aligned_all, gt_all)   # after center-align (derived vec)
    raw_dm   = dist_mae(pred_all,  gt_all)
    al_dm    = dist_mae(aligned_all, gt_all)
    raw_pos  = obj_pos_rmse(pred_all,    gt_all)
    al_pos   = obj_pos_rmse(aligned_all, gt_all)

    if corr_all is not None:
        c_vl2  = vec_l2(corr_all,    gt_all)
        ca_vl2 = vec_l2(corr_al_all, gt_all)
        c_dm   = dist_mae(corr_all,    gt_all)
        ca_dm  = dist_mae(corr_al_all, gt_all)
        c_pos  = obj_pos_rmse(corr_all,    gt_all)
        ca_pos = obj_pos_rmse(corr_al_all, gt_all)

    # ── print table ───────────────────────────────────────────────────────────
    W = 90
    hdr = f"{'Metric':<28}  {'Raw':>10}  {'Raw+align':>10}"
    if corr_all is not None:
        hdr += f"  {'MLP':>10}  {'MLP+align':>10}"
    print("\n" + "="*W)
    print(hdr)
    print("="*W)

    def row(label, raw_t, al_t, c_t=None, ca_t=None, stat="mean"):
        fn = {"mean": lambda t: t.mean().item(),
              "median": lambda t: t.median().item(),
              "p90": lambda t: torch.quantile(t, 0.90).item()}[stat]
        rv = fn(raw_t) * 100; av = fn(al_t) * 100
        line = f"  {label:<26}  {rv:>10.2f}  {av:>10.2f} ({av-rv:+.2f})"
        if c_t is not None and ca_t is not None:
            cv = fn(c_t) * 100; cav = fn(ca_t) * 100
            line += f"  {cv:>10.2f}  {cav:>10.2f} ({cav-rv:+.2f})"
        return line

    has_mlp = corr_all is not None
    for label, raw_t, al_t, c_t, ca_t, stat in [
        ("Vec L2 mean (cm)",    raw_vl2, al_vl2, c_vl2  if has_mlp else None, ca_vl2  if has_mlp else None, "mean"),
        ("Vec L2 median (cm)",  raw_vl2, al_vl2, c_vl2  if has_mlp else None, ca_vl2  if has_mlp else None, "median"),
        ("Vec L2 p90 (cm)",     raw_vl2, al_vl2, c_vl2  if has_mlp else None, ca_vl2  if has_mlp else None, "p90"),
        ("Dist MAE mean (cm)",  raw_dm,  al_dm,  c_dm   if has_mlp else None, ca_dm   if has_mlp else None, "mean"),
        ("Obj pos RMSE mean",   raw_pos, al_pos, c_pos  if has_mlp else None, ca_pos  if has_mlp else None, "mean"),
    ]:
        print(row(label, raw_t, al_t, c_t, ca_t, stat))

    print("="*W)
    print("\nNote: +align = shift (pred_obj1, pred_obj2) so their midpoint == GT midpoint.")
    print("      Derived vector (obj2−obj1) is unchanged; only absolute position shifts.")
    if corr_all is None:
        print("      Run without --no-mlp to include MLP-corrected columns.")

    # ── save per-sample results ────────────────────────────────────────────────
    records = []
    for i in range(N):
        rec = {
            "idx":      i,
            "raw_vl2":  float(raw_vl2[i] * 100),
            "al_vl2":   float(al_vl2[i]  * 100),
            "al_gain":  float((raw_vl2[i] - al_vl2[i]) * 100),
        }
        if has_mlp:
            rec["mlp_vl2"]    = float(c_vl2[i]  * 100)
            rec["mlpal_vl2"]  = float(ca_vl2[i] * 100)
            rec["mlpal_gain"] = float((c_vl2[i] - ca_vl2[i]) * 100)
        records.append(rec)

    out_jsonl = args.output / "per_sample.jsonl"
    with open(out_jsonl, "w") as f:
        for r in records: f.write(json.dumps(r) + "\n")

    metrics = {
        "n": N,
        "raw":        {"vec_l2_mean": float(raw_vl2.mean()*100),
                       "vec_l2_median": float(raw_vl2.median()*100),
                       "vec_l2_p90": float(torch.quantile(raw_vl2,0.9)*100),
                       "dist_mae": float(raw_dm.mean()*100)},
        "center_aligned": {"vec_l2_mean": float(al_vl2.mean()*100),
                           "vec_l2_median": float(al_vl2.median()*100),
                           "vec_l2_p90": float(torch.quantile(al_vl2,0.9)*100),
                           "dist_mae": float(al_dm.mean()*100)},
    }
    if has_mlp:
        metrics["mlp"] = {"vec_l2_mean": float(c_vl2.mean()*100),
                          "vec_l2_median": float(c_vl2.median()*100),
                          "vec_l2_p90": float(torch.quantile(c_vl2,0.9)*100),
                          "dist_mae": float(c_dm.mean()*100)}
        metrics["mlp_center_aligned"] = {
            "vec_l2_mean": float(ca_vl2.mean()*100),
            "vec_l2_median": float(ca_vl2.median()*100),
            "vec_l2_p90": float(torch.quantile(ca_vl2,0.9)*100),
            "dist_mae": float(ca_dm.mean()*100)}

    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ── plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        DARK = "#0f1117"; AX = "#1a1d27"; GRID = "#2a2d3a"; TXT = "#e0e0e0"
        BLUE = "#4c9eff"; ORANGE = "#ff7c43"; GREEN = "#5cdb5c"; PURPLE = "#c084fc"
        YELLOW = "#f5c542"

        def sax(ax, title):
            ax.set_facecolor(AX)
            ax.tick_params(colors=TXT, labelsize=9)
            for lbl in (ax.xaxis.label, ax.yaxis.label, ax.title):
                lbl.set_color(TXT)
            ax.set_title(title, fontsize=11, fontweight="bold", pad=7)
            for sp in ax.spines.values(): sp.set_edgecolor(GRID)
            ax.yaxis.grid(True, color=GRID, lw=0.6, ls="--"); ax.set_axisbelow(True)

        n_cols = 3 if corr_all is None else 4
        fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
        fig.patch.set_facecolor(DARK)

        raw_cm = raw_vl2.numpy() * 100
        al_cm  = al_vl2.numpy()  * 100
        bins   = np.linspace(0, np.percentile(raw_cm, 97), 40)

        def hist_pair(ax, a, b, la, lb, ca, cb, title):
            ax.hist(np.clip(a, bins[0], bins[-1]), bins=bins, color=ca, alpha=0.6,
                    label=f"{la} μ={a.mean():.2f}cm", density=True)
            ax.hist(np.clip(b, bins[0], bins[-1]), bins=bins, color=cb, alpha=0.75,
                    label=f"{lb} μ={b.mean():.2f}cm", density=True)
            ax.axvline(a.mean(), color=ca, lw=1.5, ls="--")
            ax.axvline(b.mean(), color=cb, lw=1.5, ls="--")
            ax.set_xlabel("Vec L2 error (cm)"); ax.set_ylabel("Density")
            ax.legend(fontsize=8, facecolor=AX, labelcolor=TXT, edgecolor=GRID)
            sax(ax, title)

        # 1. Raw vs Raw+align
        hist_pair(axes[0], raw_cm, al_cm, "Raw", "Raw+align",
                  ORANGE, BLUE, "Raw  vs  Center-Aligned")

        # 2. Scatter: raw_vl2 vs al_vl2 (per sample gain)
        ax = axes[1]
        ax.scatter(raw_cm, al_cm, s=5, alpha=0.3, color=BLUE)
        lim = max(raw_cm.max(), al_cm.max()) * 1.05
        ax.plot([0, lim], [0, lim], color=GRID, lw=1, ls="--", label="no change")
        ax.set_xlabel("Raw vec L2 (cm)"); ax.set_ylabel("Aligned vec L2 (cm)")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.legend(fontsize=8, facecolor=AX, labelcolor=TXT, edgecolor=GRID)
        sax(ax, "Per-sample: Raw vs Center-Aligned")

        # 3. CDF
        ax = axes[2]
        for arr, lbl, col in [(raw_cm, "Raw", ORANGE), (al_cm, "Raw+align", BLUE)]:
            s = np.sort(arr)
            ax.plot(s, np.arange(1, len(s)+1)/len(s)*100, lw=2, color=col, label=lbl)
        if has_mlp:
            c_cm  = c_vl2.numpy()  * 100
            ca_cm = ca_vl2.numpy() * 100
            for arr, lbl, col in [(c_cm, "MLP", GREEN), (ca_cm, "MLP+align", YELLOW)]:
                s = np.sort(arr)
                ax.plot(s, np.arange(1, len(s)+1)/len(s)*100, lw=2, color=col, label=lbl)
        ax.set_xlabel("Vec L2 error (cm)"); ax.set_ylabel("Cumulative %")
        ax.set_xlim(0, np.percentile(raw_cm, 97))
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, facecolor=AX, labelcolor=TXT, edgecolor=GRID)
        sax(ax, "CDF — Vec L2")

        # 4. Summary bar (if MLP available)
        if has_mlp:
            c_cm  = c_vl2.numpy()  * 100
            ca_cm = ca_vl2.numpy() * 100
            ax = axes[3]
            labels = ["Mean", "Median", "p90"]
            vals = {
                "Raw":       [raw_cm.mean(), np.median(raw_cm), np.percentile(raw_cm, 90)],
                "Raw+align": [al_cm.mean(),  np.median(al_cm),  np.percentile(al_cm,  90)],
                "MLP":       [c_cm.mean(),   np.median(c_cm),   np.percentile(c_cm,   90)],
                "MLP+align": [ca_cm.mean(),  np.median(ca_cm),  np.percentile(ca_cm,  90)],
            }
            colors = [ORANGE, BLUE, GREEN, YELLOW]
            x = np.arange(len(labels)); w = 0.18
            for j, (name, col) in enumerate(zip(vals, colors)):
                bars = ax.bar(x + (j - 1.5) * w, vals[name], w,
                              color=col, alpha=0.85, label=name)
                for bar, v in zip(bars, vals[name]):
                    ax.text(bar.get_x() + bar.get_width()/2, v + 0.05,
                            f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=TXT)
            ax.set_xticks(x); ax.set_xticklabels(labels)
            ax.set_ylabel("Vec L2 error (cm)")
            ax.legend(fontsize=7, facecolor=AX, labelcolor=TXT, edgecolor=GRID, ncol=2)
            sax(ax, "Summary Comparison (cm)")

        fig.suptitle("Center-Alignment Analysis — v6 Spatial Model",
                     color=TXT, fontsize=13, fontweight="bold", y=1.01)
        plt.tight_layout()
        plot_path = args.output / "center_aligned.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"\nPlot saved → {plot_path}")

    except Exception as e:
        print(f"Plot failed: {e}")

    print(f"Results → {args.output}/")


if __name__ == "__main__":
    main()
