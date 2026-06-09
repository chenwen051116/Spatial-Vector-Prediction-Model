#!/usr/bin/env python3
"""Train the CorrectionMLP on collected (hidden_states, gt_values) pairs."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

import sys
PROJECT = Path(__file__).resolve().parent.parent  # repo root; override by editing this line
sys.path.insert(0, str(PROJECT))
from correction_mlp.model import CorrectionMLP


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",        type=Path,
                   default=PROJECT / "correction_mlp/data/train_hidden_states.pt")
    p.add_argument("--output-dir",  type=Path,
                   default=PROJECT / "correction_mlp/checkpoints")
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--batch-size",  type=int,   default=64)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--val-split",   type=float, default=0.2)
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    # ── load data ─────────────────────────────────────────────────────────────
    print(f"Loading data from {args.data}...")
    data = torch.load(args.data, map_location="cpu")
    hs = data["hidden_states"].float()   # (N, 10, 4096)
    gt = data["gt_values"].float()       # (N, 10)
    N = hs.shape[0]
    print(f"  {N} samples, hidden_states: {hs.shape}, gt: {gt.shape}")

    # ── normalize targets ─────────────────────────────────────────────────────
    gt_mean = gt.mean(0)    # (10,)
    gt_std  = gt.std(0).clamp(min=1e-6)
    gt_norm = (gt - gt_mean) / gt_std

    norm_stats = {"mean": gt_mean.tolist(), "std": gt_std.tolist()}
    with open(args.output_dir / "norm_stats.json", "w") as f:
        json.dump(norm_stats, f, indent=2)
    print(f"  Target norm stats saved.")

    # ── split ─────────────────────────────────────────────────────────────────
    val_n   = int(N * args.val_split)
    train_n = N - val_n
    dataset = TensorDataset(hs, gt_norm)
    train_ds, val_ds = random_split(dataset, [train_n, val_n],
                                    generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"  Train: {train_n}, Val: {val_n}")

    # ── model ─────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CorrectionMLP(hidden_dim=hs.shape[-1]).to(device)
    print(f"  CorrectionMLP params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # train
        model.train()
        train_loss = 0.0
        for hs_b, gt_b in train_loader:
            hs_b, gt_b = hs_b.to(device), gt_b.to(device)
            optimizer.zero_grad()
            pred = model(hs_b)
            loss = criterion(pred, gt_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * hs_b.shape[0]
        train_loss /= train_n

        # val
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for hs_b, gt_b in val_loader:
                hs_b, gt_b = hs_b.to(device), gt_b.to(device)
                pred = model(hs_b)
                val_loss += criterion(pred, gt_b).item() * hs_b.shape[0]
        val_loss /= val_n
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{args.epochs} | train={train_loss:.6f} | val={val_loss:.6f} | lr={scheduler.get_last_lr()[0]:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.output_dir / "best.pt")

    torch.save(model.state_dict(), args.output_dir / "last.pt")
    print(f"\nBest val loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
