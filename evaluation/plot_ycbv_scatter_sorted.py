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
OUT     = PROJECT / "ycbv_l2_scatter_sorted.png"

records = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]

base = np.array([r["base_vec_l2"] for r in records]) * 100
v5   = np.array([r["v5_vec_l2"]   for r in records]) * 100
hs   = np.array([r["hs_vec_l2"]   for r in records]) * 100
vm   = np.array([r["vmlp_vec_l2"] for r in records]) * 100

# each model sorted independently by its own error
x = np.arange(len(base))

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(x, np.sort(base), color="#e74c3c", linewidth=1.5, label=f"Base  (mean {np.mean(base):.1f}cm)")
ax.plot(x, np.sort(v5),   color="#3498db", linewidth=1.5, label=f"v5 raw  (mean {np.mean(v5):.1f}cm)")
ax.plot(x, np.sort(hs),   color="#2ecc71", linewidth=1.5, label=f"v5+HS-MLP  (mean {np.mean(hs):.1f}cm)")
ax.plot(x, np.sort(vm),   color="#f39c12", linewidth=1.5, label=f"v5+Val-MLP  (mean {np.mean(vm):.1f}cm)")

ax.set_xlabel("Sample rank (sorted by own error, ascending)", fontsize=11)
ax.set_ylabel("Vector L2 Error (cm)", fontsize=11)
ax.set_title("Per-sample Vector L2 Error — YCBV 1000 samples\n(each model sorted by its own error)", fontsize=13, fontweight="bold")
ax.legend(fontsize=9, loc="upper left")
ax.set_xlim(0, len(x) - 1)
ax.set_ylim(0, None)
ax.grid(axis="y", linewidth=0.4, alpha=0.5)

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved: {OUT}")
