#!/usr/bin/env python3
"""
Prepare v5 training dataset.

Changes vs v4:
  - 100k train samples (up from 30k), more real data
  - HouseCAT6D: 20k (up from 5k)
  - Chain-of-thought answer format
  - Camera intrinsics in question

Dataset split (train / val):
  LM         15000 / 1000
  HB         13000 / 1000
  HouseCAT6D 20000 / 1000   ← real, increased
  NOCS        2000 /  500   ← real, max available
  HOPE       15000 / 1000
  HANDAL     20000 / 1000
  HOT3D      15000 / 1000
  ─────────────────────────
  Total     100000 / 6500
"""
import json, random, math
from pathlib import Path

PROJECT = Path("/path/to/spatial-vector-prediction")
OUT_DIR = PROJECT / "qwen3_vl_spatial/data_v5"

SEED = 3407

# (dataset_name, jsonl_path, n_train, n_val)
SOURCES = [
    ("lm",         PROJECT / "converted_datasets/lm/lm_full.jsonl",            15000, 1000),
    ("hb",         PROJECT / "converted_datasets/hb/hb_full.jsonl",            13000, 1000),
    ("housecat6d", PROJECT / "housecat6d/housecat6d.jsonl",                     20000, 1000),
    ("nocs",       PROJECT / "data_nocs_combined/nocs_combined.jsonl",           2000,  500),
    ("hope",       PROJECT / "converted_datasets/hope/hope_full.jsonl",         15000, 1000),
    ("handal",     PROJECT / "converted_datasets/handal/handal_full.jsonl",     20000, 1000),
    ("hot3d",      PROJECT / "converted_datasets/hot3d/hot3d_full.jsonl",       15000, 1000),
]


def reservoir_sample(path: Path, n: int, rng: random.Random) -> list:
    reservoir = []
    for i, line in enumerate(open(path, encoding="utf-8", errors="ignore")):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if i < n:
            reservoir.append(row)
        else:
            j = rng.randint(0, i)
            if j < n:
                reservoir[j] = row
    return reservoir


def build_cot_question(obj1: str, obj2: str, camera_K: list) -> str:
    fx, fy = camera_K[0], camera_K[4]
    cx, cy = camera_K[2], camera_K[5]
    return (
        f"Camera intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}. "
        f"Think step by step: identify both objects in the image, estimate their 3D "
        f"positions in camera space using visual depth cues and the camera intrinsics, "
        f"then compute the spatial vector from \"{obj1}\" to \"{obj2}\". "
        f"Return your reasoning followed by a JSON object with keys: "
        f"object_1_name, object_2_name, object_1_translation_m, "
        f"object_2_translation_m, vector_object_1_to_2_m, distance_m."
    )


def build_cot_answer(row: dict) -> str:
    obj1 = row["object_1_name"]
    obj2 = row["object_2_name"]
    t1 = row["target_object_1_translation_m"]
    t2 = row["target_object_2_translation_m"]
    vec = row["target_vector_object_1_to_2_m"]
    dist = row["target_distance_m"]
    k = row.get("camera_K", [0]*9)
    fx, fy = k[0], k[4]
    cx, cy = k[2], k[5]

    reasoning = (
        f"Examining the image, I can identify \"{obj1}\" and \"{obj2}\".\n"
        f"Using the camera intrinsics (fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}) "
        f"and estimating depth from visual cues such as object size, perspective, and context:\n"
        f"- \"{obj1}\" is located at approximately [{t1[0]:.4f}, {t1[1]:.4f}, {t1[2]:.4f}] m "
        f"in camera space (depth \u2248 {t1[2]:.3f} m)\n"
        f"- \"{obj2}\" is located at approximately [{t2[0]:.4f}, {t2[1]:.4f}, {t2[2]:.4f}] m "
        f"in camera space (depth \u2248 {t2[2]:.3f} m)\n"
        f"The spatial vector from \"{obj1}\" to \"{obj2}\" is "
        f"[{vec[0]:.4f}, {vec[1]:.4f}, {vec[2]:.4f}] m "
        f"with a Euclidean distance of {dist:.4f} m.\n"
    )

    answer_json = json.dumps({
        "object_1_name": obj1,
        "object_2_name": obj2,
        "object_1_translation_m": [round(v, 5) for v in t1],
        "object_2_translation_m": [round(v, 5) for v in t2],
        "vector_object_1_to_2_m": [round(v, 5) for v in vec],
        "distance_m": round(dist, 5),
    })

    return reasoning + answer_json


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    all_train, all_val = [], []
    stats = {}

    for ds_name, path, n_train, n_val in SOURCES:
        n_total = n_train + n_val
        print(f"[{ds_name}] Sampling {n_total} from {path.name}...")
        rows = reservoir_sample(path, n_total, rng)
        rng.shuffle(rows)

        for r in rows:
            r["dataset_name"] = ds_name
            k = r.get("camera_K")
            if k and len(k) == 9:
                r["question"] = build_cot_question(
                    r["object_1_name"], r["object_2_name"], k)
                r["answer"] = build_cot_answer(r)
            # else: leave question/answer as-is (fallback)

        train_rows = rows[:n_train]
        val_rows   = rows[n_train:n_train + n_val]

        missing = sum(1 for r in train_rows + val_rows
                      if not (PROJECT / r["image_rel_path"]).exists())
        if missing:
            print(f"  WARNING: {missing} images missing")

        all_train.extend(train_rows)
        all_val.extend(val_rows)
        stats[ds_name] = {"train": len(train_rows), "val": len(val_rows)}
        print(f"  → train={len(train_rows)}, val={len(val_rows)}, missing={missing}")

    rng.shuffle(all_train)
    rng.shuffle(all_val)

    for i, r in enumerate(all_train): r["id"] = r["sample_id"] = i
    for i, r in enumerate(all_val):   r["id"] = r["sample_id"] = i

    train_path = OUT_DIR / "train.jsonl"
    val_path   = OUT_DIR / "val.jsonl"
    with open(train_path, "w") as f:
        for r in all_train: f.write(json.dumps(r) + "\n")
    with open(val_path, "w") as f:
        for r in all_val: f.write(json.dumps(r) + "\n")

    stats["_total"] = {"train": len(all_train), "val": len(all_val)}
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Show sample
    sample = all_train[0]
    print(f"\nSample question:\n  {sample['question'][:200]}")
    print(f"\nSample answer (first 300 chars):\n  {sample['answer'][:300]}")
    print(f"\n=== v5 Dataset Ready ===")
    print(f"Train: {len(all_train):,} → {train_path}")
    print(f"Val:   {len(all_val):,}  → {val_path}")
    for ds, s in stats.items():
        if ds != "_total":
            print(f"  {ds}: train={s['train']}, val={s['val']}")


if __name__ == "__main__":
    main()
