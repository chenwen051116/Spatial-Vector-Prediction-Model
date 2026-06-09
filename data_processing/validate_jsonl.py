#!/usr/bin/env python3
"""
validate_jsonl.py — Sanity-check spatial-vector JSONL files.

For every line it checks:
  1. valid JSON
  2. required fields present
  3. no self-pairs (object_1_name == object_2_name)
  4. object names are not raw "obj_NN" placeholders
  5. translations are 3-float lists within a plausible camera range
  6. vector == t2 - t1            (tolerance 1e-3 m)
  7. distance == ||vector||       (tolerance 1e-3 m)
  8. (optional) image file exists  (--image-root <dir>)

Usage:
    python validate_jsonl.py out/*.jsonl
    python validate_jsonl.py data_v6/train.jsonl --image-root /data
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path

REQUIRED = [
    "image_rel_path", "object_1_name", "object_2_name",
    "target_object_1_translation_m", "target_object_2_translation_m",
    "target_vector_object_1_to_2_m", "target_distance_m",
]
PLACEHOLDER = re.compile(r"obj[_\s]?\d+", re.IGNORECASE)
RANGE_M = 50.0  # |coordinate| sanity bound in metres


def vec3_ok(v):
    return isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)


def check_file(path: Path, image_root: Path | None) -> dict:
    counts = {k: 0 for k in
              ["lines", "bad_json", "missing_fields", "self_pair", "placeholder",
               "bad_vec", "vec_mismatch", "dist_mismatch", "out_of_range", "missing_image"]}
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line:
            continue
        counts["lines"] += 1
        try:
            r = json.loads(line)
        except Exception:
            counts["bad_json"] += 1
            continue
        if any(f not in r for f in REQUIRED):
            counts["missing_fields"] += 1
            continue
        if r["object_1_name"] == r["object_2_name"]:
            counts["self_pair"] += 1
        if PLACEHOLDER.fullmatch(str(r["object_1_name"]).strip()) or \
           PLACEHOLDER.fullmatch(str(r["object_2_name"]).strip()):
            counts["placeholder"] += 1
        t1 = r["target_object_1_translation_m"]; t2 = r["target_object_2_translation_m"]
        vec = r["target_vector_object_1_to_2_m"]; dist = r["target_distance_m"]
        if not (vec3_ok(t1) and vec3_ok(t2) and vec3_ok(vec)):
            counts["bad_vec"] += 1
            continue
        if any(abs(x) > RANGE_M for x in t1 + t2):
            counts["out_of_range"] += 1
        exp_vec = [t2[k] - t1[k] for k in range(3)]
        if any(abs(exp_vec[k] - vec[k]) > 1e-3 for k in range(3)):
            counts["vec_mismatch"] += 1
        exp_dist = math.sqrt(sum(x * x for x in vec))
        if abs(exp_dist - dist) > 1e-3:
            counts["dist_mismatch"] += 1
        if image_root is not None:
            if not (image_root / r["image_rel_path"]).exists():
                counts["missing_image"] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="jsonl files or globs")
    ap.add_argument("--image-root", default=None, help="check image_rel_path exists under this dir")
    args = ap.parse_args()

    files = [Path(p) for g in args.paths for p in glob.glob(g)]
    if not files:
        raise SystemExit("no files matched")
    image_root = Path(args.image_root) if args.image_root else None

    total_errs = 0
    for f in files:
        c = check_file(f, image_root)
        errs = sum(v for k, v in c.items() if k != "lines")
        total_errs += errs
        flag = "OK " if errs == 0 else "!! "
        print(f"{flag}{f}  ({c['lines']} lines)")
        for k, v in c.items():
            if k != "lines" and v:
                print(f"      {k}: {v}")
    print(f"\n{'PASS' if total_errs == 0 else 'ISSUES FOUND'} — {total_errs} total problems across {len(files)} file(s)")
    raise SystemExit(0 if total_errs == 0 else 1)


if __name__ == "__main__":
    main()
