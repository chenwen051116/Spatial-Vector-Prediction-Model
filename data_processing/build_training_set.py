#!/usr/bin/env python3
"""
build_training_set.py — Mix per-dataset JSONLs into train/val splits.

Reservoir-samples N rows from each source JSONL (so you never load a 100 GB file
into memory), tags each row with its split, shuffles, and writes train.jsonl and
val.jsonl. This is the generalised version of the project's `prepare_full_dataset_v5.py`.

Two ways to specify the mix:

1. A JSON mix file (--mix mix.json):
   [
     {"name": "ycbv",       "path": "out/ycbv_full.jsonl",       "n_train": 60000, "n_val": 800},
     {"name": "housecat6d", "path": "out/housecat6d_full.jsonl", "n_train": 37000, "n_val": 500}
   ]

2. Repeated --source name:path:n_train:n_val on the command line.

Example (reproduce the v6 real-only mix):
    python build_training_set.py --out-dir data_v6 --seed 3407 \
        --source ycbv:out/ycbv_full.jsonl:60000:800 \
        --source housecat6d:out/housecat6d_full.jsonl:37000:500
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def reservoir_sample(path: Path, n: int, rng: random.Random) -> list[str]:
    """Uniform sample of up to n lines from a large file, streamed (one pass)."""
    res: list[str] = []
    for i, line in enumerate(open(path, encoding="utf-8", errors="ignore")):
        line = line.strip()
        if not line:
            continue
        if len(res) < n:
            res.append(line)
        else:
            j = rng.randint(0, i)
            if j < n:
                res[j] = line
    return res


def parse_sources(args) -> list[dict]:
    if args.mix:
        return json.loads(Path(args.mix).read_text())
    out = []
    for s in args.source:
        try:
            name, path, n_train, n_val = s.split(":")
        except ValueError:
            raise SystemExit(f"--source must be name:path:n_train:n_val, got: {s}")
        out.append({"name": name, "path": path, "n_train": int(n_train), "n_val": int(n_val)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mix", default=None, help="JSON mix file")
    ap.add_argument("--source", action="append", default=[],
                    help="name:path:n_train:n_val (repeatable)")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    sources = parse_sources(args)
    if not sources:
        raise SystemExit("provide --mix or at least one --source")
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train, val = [], []
    for src in sources:
        path = Path(src["path"])
        if not path.exists():
            raise SystemExit(f"source not found: {path}")
        need = src["n_train"] + src["n_val"]
        rows = reservoir_sample(path, need, rng)
        rng.shuffle(rows)
        v = rows[: src["n_val"]]
        t = rows[src["n_val"]: src["n_val"] + src["n_train"]]
        train.extend(t)
        val.extend(v)
        print(f"{src['name']:14s} sampled {len(t):>7d} train / {len(v):>5d} val  (from {path.name})")

    rng.shuffle(train)
    rng.shuffle(val)
    (out_dir / "train.jsonl").write_text("\n".join(train) + "\n")
    (out_dir / "val.jsonl").write_text("\n".join(val) + "\n")
    print(f"\nTOTAL  {len(train)} train / {len(val)} val  ->  {out_dir}/")


if __name__ == "__main__":
    main()
