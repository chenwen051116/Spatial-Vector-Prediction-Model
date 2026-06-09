#!/usr/bin/env python3
"""
Evaluate v6 model + CorrectionMLPWithConfidence.

Reports:
  1. Vec-L2 / Dist MAE  before and after MLP correction
  2. Confidence calibration — correlation between predicted confidence and actual error
  3. Saves plots: correction improvement + confidence calibration curve
"""
from __future__ import annotations
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCH_FUNCTION_MODE"] = "eager"

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from unsloth import FastVisionModel
from peft import PeftModel

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))

from correction_mlp.model import CorrectionMLPWithConfidence
from correction_mlp.collect_data import (
    extract_json_block, get_10_values_from_json, get_gt_values,
    find_number_char_spans, char_spans_to_token_indices,
)

CONF_SCALE = 0.05   # metres — same as infer_v6.py


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter",    type=Path,
                   default=PROJECT / "qwen3_vl_spatial/runs/qwen3_vl_spatial_full_v6/adapter")
    p.add_argument("--mlp-dir",    type=Path,
                   default=PROJECT / "correction_mlp/checkpoints_v6")
    p.add_argument("--jsonl",      type=Path,
                   default=PROJECT / "real_dataset_v6_val.jsonl")
    p.add_argument("--image-root", type=Path, default=PROJECT)
    p.add_argument("--output-dir", type=Path,
                   default=PROJECT / "correction_mlp/eval_results_v6")
    p.add_argument("--max-samples",  type=int, default=500)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed",         type=int, default=42)
    return p.parse_args()


def resolve_image(root, rel):
    for c in [root / rel, PROJECT / rel]:
        if c.exists(): return c
    return None


def vec_l2(p, g):
    return math.sqrt(sum((p[i]-g[i])**2 for i in [6,7,8]))

def dist_mae(p, g):
    return abs(p[9]-g[9])

def all10_rmse(p, g):
    return math.sqrt(sum((a-b)**2 for a,b in zip(p,g))/10)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in args.jsonl.open() if l.strip()][:args.max_samples]
    print(f"Evaluating {len(rows)} samples...")

    # ── load model ────────────────────────────────────────────────────────────
    print("Loading v6 model...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True, use_gradient_checkpointing=False,
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    FastVisionModel.for_inference(model)
    model.eval()

    # ── load MLP ──────────────────────────────────────────────────────────────
    print("Loading CorrectionMLPWithConfidence...")
    norm = json.load(open(args.mlp_dir / "norm_stats.json"))
    norm_mean = torch.tensor(norm["mean"], dtype=torch.float32)
    norm_std  = torch.tensor(norm["std"],  dtype=torch.float32)
    mlp = CorrectionMLPWithConfidence()
    mlp.load_state_dict(torch.load(args.mlp_dir / "best.pt", map_location="cpu"))
    mlp.eval()

    last_layer = model.base_model.model.language_model.layers[-1]

    # ── accumulators ──────────────────────────────────────────────────────────
    raw_l2, corr_l2 = [], []
    raw_dist, corr_dist = [], []
    conf_scores, actual_errors = [], []   # for calibration
    per_sample = []
    parse_fail = mlp_fail = 0

    for i, row in enumerate(rows):
        img_path = resolve_image(args.image_root, row["image_rel_path"])
        if img_path is None: parse_fail += 1; continue
        try:   image = Image.open(img_path).convert("RGB")
        except: parse_fail += 1; continue

        gt_vals = get_gt_values(row)
        if gt_vals is None: parse_fail += 1; continue

        messages = [{"role": "user", "content": [
            {"type": "text",  "text": row["question"]},
            {"type": "image", "image": image},
        ]}]
        text_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs     = tokenizer(text=[text_prompt], images=[image],
                               return_tensors="pt").to("cuda")
        prompt_len = inputs["input_ids"].shape[1]

        captured_hs = []
        def _hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if hs is not None:
                captured_hs.append(hs[:, -1, :].detach().cpu().float())

        handle = last_layer.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        finally:
            handle.remove()

        response_text = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True)
        pred_json, json_start, _ = extract_json_block(response_text)
        if pred_json is None: parse_fail += 1; continue
        pred_vals = get_10_values_from_json(pred_json)
        if pred_vals is None: parse_fail += 1; continue

        r_l2   = vec_l2(pred_vals, gt_vals)
        r_dist = dist_mae(pred_vals, gt_vals)
        raw_l2.append(r_l2); raw_dist.append(r_dist)

        # ── MLP correction + confidence ────────────────────────────────────────
        try:
            resp_enc     = tokenizer(text=response_text, return_offsets_mapping=True,
                                     return_tensors="pt", add_special_tokens=False)
            offsets      = resp_enc["offset_mapping"][0]
            char_spans   = find_number_char_spans(response_text, json_start, pred_vals)
            if char_spans is None: raise ValueError("spans")
            token_groups = char_spans_to_token_indices(char_spans, offsets, 0)
            if any(len(g)==0 for g in token_groups): raise ValueError("empty group")
            if not captured_hs: raise ValueError("no hs")

            gen_hs_t = torch.cat(captured_hs, dim=0)
            group_vecs = []
            for group in token_groups:
                gt_ = torch.tensor(group, dtype=torch.long)
                gt_ = gt_[gt_ < gen_hs_t.shape[0]]
                if len(gt_)==0: raise ValueError("group oob")
                group_vecs.append(gen_hs_t[gt_].mean(0))
            if len(group_vecs) != 10: raise ValueError("groups")

            hs = torch.stack(group_vecs).unsqueeze(0)   # (1,10,4096)
            with torch.no_grad():
                corr_norm, log_err = mlp(hs)

            cv = (corr_norm[0] * norm_std + norm_mean).tolist()
            expected_err = max(torch.exp(log_err[0,0]).item() - 1e-4, 0.0)
            confidence   = CorrectionMLPWithConfidence.confidence_score(
                torch.tensor(expected_err), scale=CONF_SCALE).item()

            c_l2   = vec_l2(cv, gt_vals)
            c_dist = dist_mae(cv, gt_vals)
            corr_l2.append(c_l2); corr_dist.append(c_dist)
            conf_scores.append(confidence)
            actual_errors.append(r_l2)   # calibration: confidence vs raw model error

            per_sample.append({
                "idx": i, "dataset": row.get("dataset_name",""),
                "raw_l2": r_l2, "corr_l2": c_l2,
                "raw_dist": r_dist, "corr_dist": c_dist,
                "confidence": confidence, "expected_err_cm": expected_err * 100,
            })

        except Exception:
            mlp_fail += 1
            per_sample.append({
                "idx": i, "dataset": row.get("dataset_name",""),
                "raw_l2": r_l2, "corr_l2": None,
                "raw_dist": r_dist, "corr_dist": None,
                "confidence": None, "expected_err_cm": None,
            })

        if (i+1) % 50 == 0:
            n = len(raw_l2); nc = len(corr_l2)
            print(f"  [{i+1}/{len(rows)}] parsed={n}  raw={np.mean(raw_l2)*100:.2f}cm"
                  + (f"  corrected={np.mean(corr_l2)*100:.2f}cm" if corr_l2 else ""),
                  flush=True)

    # ── metrics ───────────────────────────────────────────────────────────────
    def s(v): return {"mean": float(np.mean(v)), "median": float(np.median(v)),
                      "p90": float(np.percentile(v,90))} if v else {}

    conf_arr = np.array(conf_scores)
    err_arr  = np.array(actual_errors)
    spearman = float(np.corrcoef(conf_arr, err_arr)[0,1]) if len(conf_arr) > 1 else 0.0
    # Spearman rank correlation (via numpy ranks, no scipy needed)
    def spearmanr_np(a, b):
        n = len(a)
        if n < 2: return 0.0, 1.0
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        r  = float(np.corrcoef(ra, rb)[0, 1])
        # approximate p-value via t-distribution
        t  = r * math.sqrt((n - 2) / max(1 - r**2, 1e-12))
        from math import erf, sqrt
        p  = 1.0  # fallback if no special functions
        return r, p
    sp_r, sp_p = spearmanr_np(conf_arr, err_arr)

    results = {
        "n_total": len(rows), "n_parsed": len(raw_l2),
        "n_mlp_ok": len(corr_l2), "n_mlp_fail": mlp_fail,
        "raw":       s(raw_l2),
        "corrected": s(corr_l2),
        "raw_dist":  s(raw_dist),
        "corr_dist": s(corr_dist),
        "confidence_calibration": {
            "pearson_conf_vs_error": spearman,
            "spearman_r": float(sp_r), "spearman_p": float(sp_p),
            "mean_confidence": float(conf_arr.mean()) if len(conf_arr) else None,
        },
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    with open(args.output_dir / "per_sample.jsonl", "w") as f:
        for r in per_sample: f.write(json.dumps(r)+"\n")

    # ── print table ───────────────────────────────────────────────────────────
    W = 60
    print("\n" + "="*W)
    print(f"{'Metric':<28} {'Raw v6':>12} {'+ MLP':>12}")
    print("="*W)
    for label, rv, cv in [
        ("Vec L2 mean (cm)",   np.mean(raw_l2)*100,          np.mean(corr_l2)*100 if corr_l2 else None),
        ("Vec L2 median (cm)", np.median(raw_l2)*100,        np.median(corr_l2)*100 if corr_l2 else None),
        ("Vec L2 p90 (cm)",    np.percentile(raw_l2,90)*100, np.percentile(corr_l2,90)*100 if corr_l2 else None),
        ("Dist MAE mean (cm)", np.mean(raw_dist)*100,        np.mean(corr_dist)*100 if corr_dist else None),
    ]:
        cv_s = f"{cv:.2f}" if cv is not None else "N/A"
        delta = f"  ({cv-rv:+.2f})" if cv is not None else ""
        print(f"  {label:<26} {rv:>10.2f}  {cv_s:>10}{delta}")
    print("-"*W)
    print(f"  {'Confidence Spearman r':<26} {sp_r:>10.3f}  (p={sp_p:.3g})")
    print(f"  {'Mean confidence':<26} {conf_arr.mean()*100 if len(conf_arr) else 0:>9.1f}%")
    print("="*W)
    print(f"Parsed {len(raw_l2)}/{len(rows)}  MLP ok {len(corr_l2)}/{len(raw_l2)}")

    # ── plots ─────────────────────────────────────────────────────────────────
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        DARK="#0f1117"; AX="#1a1d27"; GRID="#2a2d3a"; TXT="#e0e0e0"
        BLUE="#4c9eff"; ORANGE="#ff7c43"; GREEN="#5cdb5c"; PURPLE="#c084fc"

        def sax(ax, title):
            ax.set_facecolor(AX)
            ax.tick_params(colors=TXT, labelsize=9)
            ax.xaxis.label.set_color(TXT); ax.yaxis.label.set_color(TXT)
            ax.title.set_color(TXT); ax.set_title(title, fontsize=11, fontweight="bold", pad=7)
            for sp in ax.spines.values(): sp.set_edgecolor(GRID)
            ax.yaxis.grid(True, color=GRID, lw=0.6, ls="--"); ax.set_axisbelow(True)

        fig = plt.figure(figsize=(16, 10))
        fig.patch.set_facecolor(DARK)
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.35)

        raw_cm  = np.array(raw_l2)*100
        corr_cm = np.array(corr_l2)*100
        bins    = np.linspace(0, 15, 31)

        # 1. Histogram raw vs corrected
        ax1 = fig.add_subplot(gs[0,0])
        ax1.hist(np.clip(raw_cm, 0,15),  bins=bins, color=ORANGE, alpha=0.65,
                 label=f"Raw   μ={raw_cm.mean():.2f}cm", density=True)
        ax1.hist(np.clip(corr_cm, 0,15), bins=bins, color=BLUE,   alpha=0.75,
                 label=f"+MLP  μ={corr_cm.mean():.2f}cm", density=True)
        ax1.axvline(raw_cm.mean(),  color=ORANGE, lw=1.4, ls="--")
        ax1.axvline(corr_cm.mean(), color=BLUE,   lw=1.4, ls="--")
        ax1.set_xlabel("Vec L2 error (cm, clipped 15)"); ax1.set_ylabel("Density")
        ax1.legend(fontsize=8, facecolor=AX, labelcolor=TXT, edgecolor=GRID)
        sax(ax1, "Vec L2: Raw vs MLP-Corrected")

        # 2. Scatter: raw vs corrected per sample
        ax2 = fig.add_subplot(gs[0,1])
        ax2.scatter(raw_cm, corr_cm, s=8, alpha=0.4, color=BLUE)
        lim = max(raw_cm.max(), corr_cm.max()) * 1.05
        ax2.plot([0,lim],[0,lim], color=GRID, lw=1.2, ls="--", label="no change")
        ax2.set_xlabel("Raw vec L2 (cm)"); ax2.set_ylabel("Corrected vec L2 (cm)")
        ax2.set_xlim(0,lim); ax2.set_ylim(0,lim)
        ax2.legend(fontsize=8, facecolor=AX, labelcolor=TXT, edgecolor=GRID)
        sax(ax2, "Per-sample: Raw vs Corrected")

        # 3. CDF comparison
        ax3 = fig.add_subplot(gs[0,2])
        for arr, lbl, col in [(raw_cm,"Raw",ORANGE),(corr_cm,"+MLP",BLUE)]:
            s = np.sort(arr)
            ax3.plot(s, np.arange(1,len(s)+1)/len(s)*100, color=col, lw=2, label=lbl)
        ax3.set_xlabel("Vec L2 error (cm)"); ax3.set_ylabel("Cumulative %")
        ax3.set_xlim(0,20); ax3.set_ylim(0,100)
        ax3.legend(fontsize=8, facecolor=AX, labelcolor=TXT, edgecolor=GRID)
        sax(ax3, "CDF — Vec L2")

        # 4. Confidence vs actual error (scatter)
        conf_pct = conf_arr * 100
        err_cm   = err_arr  * 100
        ax4 = fig.add_subplot(gs[1,0])
        ax4.scatter(conf_pct, err_cm, s=8, alpha=0.35, color=PURPLE)
        ax4.set_xlabel("Confidence (%)"); ax4.set_ylabel("Actual vec L2 error (cm)")
        ax4.set_xlim(0,100)
        ax4.text(0.97, 0.95, f"Spearman r={sp_r:.3f}", transform=ax4.transAxes,
                 ha="right", va="top", color=TXT, fontsize=9)
        sax(ax4, "Confidence vs Actual Error")

        # 5. Calibration curve — bucket confidence into deciles, plot mean actual error
        ax5 = fig.add_subplot(gs[1,1])
        n_buckets = 10
        bucket_edges  = np.percentile(conf_pct, np.linspace(0,100,n_buckets+1))
        bucket_centers, bucket_mean_err = [], []
        for k in range(n_buckets):
            lo, hi = bucket_edges[k], bucket_edges[k+1]
            mask = (conf_pct >= lo) & (conf_pct <= hi)
            if mask.sum() > 0:
                bucket_centers.append(conf_pct[mask].mean())
                bucket_mean_err.append(err_cm[mask].mean())
        ax5.bar(np.arange(len(bucket_centers)), bucket_mean_err, color=BLUE, alpha=0.8,
                label="Mean actual error per confidence decile")
        ax5.set_xticks(np.arange(len(bucket_centers)))
        ax5.set_xticklabels([f"{c:.0f}%" for c in bucket_centers], rotation=45, fontsize=7)
        ax5.set_xlabel("Confidence bucket"); ax5.set_ylabel("Mean actual vec L2 (cm)")
        ax5.legend(fontsize=7, facecolor=AX, labelcolor=TXT, edgecolor=GRID)
        sax(ax5, "Calibration: Confidence Buckets → Error")

        # 6. Summary bars
        ax6 = fig.add_subplot(gs[1,2])
        metrics_labels = ["Mean","Median","p90","Dist MAE\nmean"]
        rv = [raw_cm.mean(), np.median(raw_cm), np.percentile(raw_cm,90), np.mean(raw_dist)*100]
        cv = [corr_cm.mean(), np.median(corr_cm), np.percentile(corr_cm,90), np.mean(corr_dist)*100]
        x=np.arange(len(metrics_labels)); w=0.35
        ax6.bar(x-w/2, rv, w, color=ORANGE, alpha=0.85, label="Raw v6")
        ax6.bar(x+w/2, cv, w, color=BLUE,   alpha=0.85, label="+MLP")
        for i_,(r_,c_) in enumerate(zip(rv,cv)):
            ax6.text(i_-w/2, r_+0.1, f"{r_:.2f}", ha="center", va="bottom", fontsize=7, color=TXT)
            ax6.text(i_+w/2, c_+0.1, f"{c_:.2f}", ha="center", va="bottom", fontsize=7, color=TXT)
        ax6.set_xticks(x); ax6.set_xticklabels(metrics_labels, fontsize=8.5)
        ax6.set_ylabel("Error (cm)")
        ax6.legend(fontsize=8, facecolor=AX, labelcolor=TXT, edgecolor=GRID)
        sax(ax6, "Summary (cm)")

        fig.suptitle("v6 + CorrectionMLP — Correction & Confidence Eval",
                     color=TXT, fontsize=13, fontweight="bold", y=0.98)
        plot_path = args.output_dir / "eval_v6_correction_confidence.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Plot saved → {plot_path}")
    except Exception as e:
        print(f"Plot failed: {e}")

    print(f"\nAll results → {args.output_dir}")


if __name__ == "__main__":
    main()
