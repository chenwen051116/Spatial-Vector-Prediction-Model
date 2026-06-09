#!/usr/bin/env python3
"""
Run eval → if HS-MLP not better than raw, collect another 10k, retrain, re-eval.
Repeats until HS-MLP beats raw on vector L2, or MAX_ROUNDS reached.
"""
import json, os, subprocess, sys, time
from pathlib import Path

PROJECT  = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
PYTHON   = str(PROJECT / "venv_qwen3/bin/python3")
MAX_ROUNDS = 3   # collect up to 3 extra 10k batches before giving up

def run(cmd, log_path, label):
    print(f"\n{'='*60}", flush=True)
    print(f"[{label}] Starting...", flush=True)
    print(f"  log → {log_path}", flush=True)
    with open(log_path, "w") as f:
        proc = subprocess.Popen(cmd, cwd=str(PROJECT), stdout=f, stderr=f)
    print(f"  PID: {proc.pid}", flush=True)

    # tail log every 60s while running
    last_size = 0
    while proc.poll() is None:
        time.sleep(60)
        try:
            text = Path(log_path).read_text()
            lines = text.splitlines()
            if len(text) > last_size:
                # print new lines since last check
                new_text = text[last_size:]
                for l in new_text.splitlines()[-3:]:
                    print(f"  {l}", flush=True)
                last_size = len(text)
        except Exception:
            pass

    # print last few lines
    try:
        for l in Path(log_path).read_text().splitlines()[-5:]:
            print(f"  {l}", flush=True)
    except Exception:
        pass

    if proc.returncode != 0:
        print(f"[{label}] FAILED (exit {proc.returncode})", flush=True)
        sys.exit(1)
    print(f"[{label}] Done.", flush=True)


def read_metrics():
    p = PROJECT / "correction_mlp/eval_results/eval_metrics.json"
    with open(p) as f:
        return json.load(f)


def hs_beats_raw(metrics):
    raw = metrics["raw"]["vector_l2_m"]["mean"]
    hs  = metrics["hs_mlp_corrected"]["vector_l2_m"]["mean"]
    return hs < raw


def print_summary(metrics):
    r  = metrics["raw"]
    h  = metrics["hs_mlp_corrected"]
    v  = metrics["value_mlp_corrected"]
    print(f"\n{'='*64}", flush=True)
    print(f"{'Metric':<24} {'Raw':>10} {'HS-MLP':>10} {'Value-MLP':>10}", flush=True)
    print(f"{'='*64}", flush=True)
    def cm(x): return f"{x*100:.2f}cm" if x is not None else "N/A"
    for k, label in [("vector_l2_m","Vector L2 mean"),
                     ("distance_mae_m","Dist MAE mean"),
                     ("all10_rmse_m","All-10 RMSE mean")]:
        print(f"  {label:<22} {cm(r[k]['mean']):>10} {cm(h[k]['mean']):>10} {cm(v[k]['mean']):>10}", flush=True)
    print(f"{'='*64}", flush=True)


# ── Step 1: eval with current (10k-trained) checkpoint ───────────────────────
run(
    [PYTHON, "-u", "correction_mlp/eval.py", "--max-samples", "200", "--random-sample"],
    PROJECT / "correction_mlp_eval.log",
    "eval"
)
metrics = read_metrics()
print_summary(metrics)

round_num = 0
while not hs_beats_raw(metrics) and round_num < MAX_ROUNDS:
    round_num += 1
    raw_l2 = metrics["raw"]["vector_l2_m"]["mean"] * 100
    hs_l2  = metrics["hs_mlp_corrected"]["vector_l2_m"]["mean"] * 100
    print(f"\nHS-MLP ({hs_l2:.2f}cm) still worse than raw ({raw_l2:.2f}cm).", flush=True)
    print(f"Collecting another 10k batch (round {round_num}/{MAX_ROUNDS})...", flush=True)

    # ── collect 10k more ──────────────────────────────────────────────────
    collect_log = PROJECT / f"correction_mlp_collect_extra{round_num}.log"
    run(
        [PYTHON, "-u", "correction_mlp/collect_data.py", "--max-samples", "10000",
         "--output", str(PROJECT / "correction_mlp/data/train_hidden_states_extra.pt")],
        collect_log,
        f"collect-extra-{round_num}"
    )

    # ── merge with existing data ──────────────────────────────────────────
    print("\nMerging datasets...", flush=True)
    merge_script = f"""
import torch, sys
from pathlib import Path
PROJECT = Path("{PROJECT}")
a = torch.load(PROJECT / "correction_mlp/data/train_hidden_states.pt",     map_location="cpu")
b = torch.load(PROJECT / "correction_mlp/data/train_hidden_states_extra.pt", map_location="cpu")
merged = {{
    "hidden_states": torch.cat([a["hidden_states"], b["hidden_states"]], dim=0),
    "gt_values":     torch.cat([a["gt_values"],     b["gt_values"]],     dim=0),
}}
torch.save(merged, PROJECT / "correction_mlp/data/train_hidden_states.pt")
n = merged["hidden_states"].shape[0]
print(f"Merged dataset: {{n}} samples")
"""
    result = subprocess.run([PYTHON, "-c", merge_script], capture_output=True, text=True, cwd=str(PROJECT))
    print(result.stdout.strip(), flush=True)
    if result.returncode != 0:
        print("Merge failed:", result.stderr, flush=True)
        sys.exit(1)

    # ── retrain ───────────────────────────────────────────────────────────
    train_log = PROJECT / f"correction_mlp_train_extra{round_num}.log"
    run(
        [PYTHON, "-u", "correction_mlp/train.py"],
        train_log,
        f"train-extra-{round_num}"
    )

    # ── re-eval ───────────────────────────────────────────────────────────
    run(
        [PYTHON, "-u", "correction_mlp/eval.py", "--max-samples", "200", "--random-sample"],
        PROJECT / "correction_mlp_eval.log",
        f"eval-extra-{round_num}"
    )
    metrics = read_metrics()
    print_summary(metrics)


# ── Final verdict ─────────────────────────────────────────────────────────────
raw_l2 = metrics["raw"]["vector_l2_m"]["mean"] * 100
hs_l2  = metrics["hs_mlp_corrected"]["vector_l2_m"]["mean"] * 100
val_l2 = metrics["value_mlp_corrected"]["vector_l2_m"]["mean"] * 100
print(flush=True)
if hs_beats_raw(metrics):
    print(f"HS-MLP BEATS raw: {hs_l2:.2f}cm < {raw_l2:.2f}cm", flush=True)
else:
    print(f"HS-MLP did not beat raw after {round_num} extra round(s). "
          f"Best HS: {hs_l2:.2f}cm, Raw: {raw_l2:.2f}cm.", flush=True)
print(f"Value-MLP: {val_l2:.2f}cm", flush=True)
print("All done.", flush=True)
