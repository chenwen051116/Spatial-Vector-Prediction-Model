#!/usr/bin/env python3
"""
Train CorrectionMLPWithConfidence on v6 hidden states.

Joint loss:
    L = MSE(correction, gt_norm)  +  λ * Huber(log_error_pred, log_actual_l2)

The confidence target is the actual vec-L2 error the base v6 model made on each sample,
computed from pred_values (indices 6-8 = spatial vector) vs gt_values (same indices).

Usage:
    python correction_mlp/train_v6.py
    python correction_mlp/train_v6.py --data correction_mlp/data/v6_hidden_states.pt
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

import sys
PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))
from correction_mlp.model import CorrectionMLPWithConfidence

VEC_IDX = slice(6, 9)   # indices of spatial vector in the 10-value array


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",       type=Path,
                   default=PROJECT / "correction_mlp/data/v6_hidden_states.pt")
    p.add_argument("--output-dir", type=Path,
                   default=PROJECT / "correction_mlp/checkpoints_v6")
    p.add_argument("--epochs",     type=int,   default=60)
    p.add_argument("--batch-size", type=int,   default=64)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--val-split",  type=float, default=0.15)
    p.add_argument("--conf-lambda",type=float, default=0.5,
                   help="Weight on confidence loss vs correction loss")
    p.add_argument("--seed",       type=int,   default=42)
    return p.parse_args()


def actual_vec_l2(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Compute per-sample vec-L2 error (metres) from raw 10-value tensors."""
    return (pred[:, VEC_IDX] - gt[:, VEC_IDX]).norm(dim=-1)  # (N,)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    # ── load data ─────────────────────────────────────────────────────────────
    print(f"Loading {args.data} ...")
    data = torch.load(args.data, map_location="cpu")
    hs   = data["hidden_states"].float()   # (N, 10, 4096)
    gt   = data["gt_values"].float()       # (N, 10)
    pred = data["pred_values"].float()     # (N, 10)
    N    = hs.shape[0]
    print(f"  {N} samples | hs={hs.shape} gt={gt.shape} pred={pred.shape}")

    # ── confidence target: actual vec-L2 error ───────────────────────────────
    actual_l2  = actual_vec_l2(pred, gt)            # (N,)  in metres
    log_target = torch.log(actual_l2 + 1e-4)        # log scale for stability
    print(f"  Actual vec-L2: mean={actual_l2.mean()*100:.2f}cm  "
          f"median={actual_l2.median()*100:.2f}cm  "
          f"p90={torch.quantile(actual_l2, 0.9)*100:.2f}cm")

    # ── normalize correction targets ─────────────────────────────────────────
    gt_mean = gt.mean(0)
    gt_std  = gt.std(0).clamp(min=1e-6)
    gt_norm = (gt - gt_mean) / gt_std

    json.dump({"mean": gt_mean.tolist(), "std": gt_std.tolist()},
              open(args.output_dir / "norm_stats.json", "w"), indent=2)

    # ── split ─────────────────────────────────────────────────────────────────
    val_n   = max(1, int(N * args.val_split))
    train_n = N - val_n
    dataset = TensorDataset(hs, gt_norm, log_target.unsqueeze(1))
    train_ds, val_ds = random_split(
        dataset, [train_n, val_n],
        generator=torch.Generator().manual_seed(args.seed)
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"  Train: {train_n}  Val: {val_n}")

    # ── model ─────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = CorrectionMLPWithConfidence(hidden_dim=hs.shape[-1]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  CorrectionMLPWithConfidence params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    corr_loss_fn = nn.MSELoss()
    conf_loss_fn = nn.HuberLoss(delta=1.0)   # robust to outlier errors

    best_val = math.inf

    for epoch in range(1, args.epochs + 1):
        # train
        model.train()
        t_corr = t_conf = 0.0
        for hs_b, gt_b, lgt_b in train_loader:
            hs_b, gt_b, lgt_b = hs_b.to(device), gt_b.to(device), lgt_b.to(device)
            optimizer.zero_grad()
            corr_pred, log_err_pred = model(hs_b)
            loss_corr = corr_loss_fn(corr_pred, gt_b)
            loss_conf = conf_loss_fn(log_err_pred, lgt_b)
            loss = loss_corr + args.conf_lambda * loss_conf
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_corr += loss_corr.item() * hs_b.shape[0]
            t_conf += loss_conf.item() * hs_b.shape[0]
        t_corr /= train_n; t_conf /= train_n

        # val
        model.eval()
        v_corr = v_conf = 0.0
        with torch.no_grad():
            for hs_b, gt_b, lgt_b in val_loader:
                hs_b, gt_b, lgt_b = hs_b.to(device), gt_b.to(device), lgt_b.to(device)
                corr_pred, log_err_pred = model(hs_b)
                v_corr += corr_loss_fn(corr_pred, gt_b).item() * hs_b.shape[0]
                v_conf += conf_loss_fn(log_err_pred, lgt_b).item() * hs_b.shape[0]
        v_corr /= val_n; v_conf /= val_n
        val_total = v_corr + args.conf_lambda * v_conf
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{args.epochs} | "
                  f"train corr={t_corr:.5f} conf={t_conf:.5f} | "
                  f"val corr={v_corr:.5f} conf={v_conf:.5f} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

        if val_total < best_val:
            best_val = val_total
            torch.save(model.state_dict(), args.output_dir / "best.pt")

    torch.save(model.state_dict(), args.output_dir / "last.pt")
    print(f"\nBest val loss: {best_val:.6f}")
    print(f"Checkpoints → {args.output_dir}")


if __name__ == "__main__":
    main()
