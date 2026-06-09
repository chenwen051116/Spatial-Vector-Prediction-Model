#!/usr/bin/env python3
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Liberation Sans"
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
DATA    = PROJECT / "ycbv_eval_all_models/per_sample.jsonl"
OUT     = PROJECT / "ycbv_l2_distribution.png"

records = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]

base = [r["base_vec_l2"] for r in records if r.get("base_vec_l2") is not None]
v5   = [r["v5_vec_l2"]   for r in records if r.get("v5_vec_l2")   is not None]
hs   = [r["hs_vec_l2"]   for r in records if r.get("hs_vec_l2")   is not None]
vm   = [r["vmlp_vec_l2"] for r in records if r.get("vmlp_vec_l2") is not None]

# convert to cm
base_cm = np.array(base) * 100
v5_cm   = np.array(v5)   * 100
hs_cm   = np.array(hs)   * 100
vm_cm   = np.array(vm)   * 100

COLORS = {
    "Base":     "#e74c3c",
    "v5 raw":   "#3498db",
    "v5+HS-MLP":"#2ecc71",
    "v5+Val-MLP":"#f39c12",
}

datasets = [
    ("Base",      base_cm),
    ("v5 raw",    v5_cm),
    ("v5+HS-MLP", hs_cm),
    ("v5+Val-MLP",vm_cm),
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Vector L2 Error Distribution — YCBV (1000 samples)", fontsize=14, fontweight="bold")

# ── Panel 1: Histogram ────────────────────────────────────────────────────────
ax = axes[0]
bins = np.linspace(0, 80, 50)
for label, data in datasets:
    ax.hist(data, bins=bins, alpha=0.45, label=label, color=COLORS[label], density=True)
for label, data in datasets:
    ax.axvline(np.mean(data), color=COLORS[label], linestyle="--", linewidth=1.5)
ax.set_xlabel("Vector L2 Error (cm)")
ax.set_ylabel("Density")
ax.set_title("Histogram (dashed = mean)")
ax.legend(fontsize=8)
ax.set_xlim(0, 80)

# ── Panel 2: CDF ──────────────────────────────────────────────────────────────
ax = axes[1]
for label, data in datasets:
    s = np.sort(data)
    y = np.arange(1, len(s)+1) / len(s)
    ax.plot(s, y, color=COLORS[label], linewidth=2, label=label)
ax.axhline(0.5,  color="gray", linestyle=":", linewidth=0.8)
ax.axhline(0.9,  color="gray", linestyle=":", linewidth=0.8)
ax.text(81, 0.50, "50%", va="center", fontsize=7, color="gray")
ax.text(81, 0.90, "90%", va="center", fontsize=7, color="gray")
ax.set_xlabel("Vector L2 Error (cm)")
ax.set_ylabel("Cumulative Fraction")
ax.set_title("CDF")
ax.legend(fontsize=8)
ax.set_xlim(0, 100)
ax.set_ylim(0, 1)

# ── Panel 3: Box plot ─────────────────────────────────────────────────────────
ax = axes[2]
labels_ordered = [l for l, _ in datasets]
data_ordered   = [d for _, d in datasets]
bp = ax.boxplot(data_ordered, patch_artist=True, notch=False,
                medianprops=dict(color="black", linewidth=2),
                whiskerprops=dict(linewidth=1.2),
                capprops=dict(linewidth=1.2),
                flierprops=dict(marker=".", markersize=2, alpha=0.3))
for patch, (label, _) in zip(bp["boxes"], datasets):
    patch.set_facecolor(COLORS[label])
    patch.set_alpha(0.7)
ax.set_xticklabels(labels_ordered, fontsize=9)
ax.set_ylabel("Vector L2 Error (cm)")
ax.set_title("Box Plot")
ax.set_ylim(0, None)

# annotate means
for i, (label, data) in enumerate(datasets, start=1):
    ax.text(i, np.mean(data) + 1, f"{np.mean(data):.1f}", ha="center",
            fontsize=8, color=COLORS[label], fontweight="bold")

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved: {OUT}")

# print quick stats
print(f"\n{'Model':<14} {'Mean':>8} {'Median':>8} {'P90':>8} {'N':>6}")
print("-" * 48)
for label, data in datasets:
    print(f"{label:<14} {np.mean(data):>7.2f}cm {np.median(data):>7.2f}cm "
          f"{np.percentile(data,90):>7.2f}cm {len(data):>6}")
