#!/usr/bin/env python3
"""
Convert HouseCat6D raw scenes to our JSONL training format.

Dataset structure per scene:
  scene_name/
    rgb/{idx:06d}.png
    labels/{idx:06d}_label.pkl   → dict with 'translations' (and 'rotations')
    meta.txt                     → lines: "instance_id class_id category-objectname"
    intrinsics.txt               → 3x3 camera matrix

Object categories (class_id → name):
  1:box  2:bottle  3:can  4:cup  5:remote
  6:teapot  7:cutlery  8:glass  9:shoe  10:tube

Filtering rules:
  - Skip same-category pairs (would produce "bottle vs bottle" etc.)
  - Keep only pairs where both objects have valid translations
  - Use category-level names (not specific product names like "bottle-85_alcool")
"""

import argparse
import json
import math
import os
import pickle
import random
from collections import defaultdict
from pathlib import Path


CLS_ID_TO_NAME = {
    1: "box",
    2: "bottle",
    3: "can",
    4: "cup",
    5: "remote",
    6: "teapot",
    7: "cutlery",
    8: "glass",
    9: "shoe",
    10: "tube",
}

QUESTION_TEMPLATE = (
    'What is the spatial vector from "{obj1}" to "{obj2}" in camera space? '
    'Also provide both object coordinates. '
    'Return JSON only with keys: object_1_name, object_2_name, '
    'object_1_translation_m, object_2_translation_m, vector_object_1_to_2_m, distance_m.'
)


def load_meta(scene_dir: Path) -> list[dict]:
    """Parse meta.txt → list of {instance_id, class_id, category, full_name}."""
    meta_path = scene_dir / "meta.txt"
    if not meta_path.exists():
        return []
    objects = []
    with open(meta_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            instance_id = int(parts[0])
            class_id = int(parts[1])
            full_name = parts[2]  # e.g. "bottle-85_alcool"
            category = CLS_ID_TO_NAME.get(class_id)
            if category is None:
                continue  # unknown category, skip
            objects.append({
                "instance_id": instance_id,
                "class_id": class_id,
                "category": category,
                "full_name": full_name,
            })
    return objects


def load_label(label_path: Path) -> dict | None:
    """Load a label pkl file."""
    try:
        with open(label_path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def vec3(arr) -> list[float]:
    return [round(float(arr[0]), 8), round(float(arr[1]), 8), round(float(arr[2]), 8)]


def l2(a, b) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def convert_scene(
    scene_dir: Path,
    output_images_dir: Path,
    scene_name: str,
    source_split: str,
) -> list[dict]:
    """Convert one scene directory to a list of JSONL rows."""
    objects = load_meta(scene_dir)
    if not objects:
        return []

    # Count categories — detect duplicate-category objects in this scene
    from collections import Counter
    cat_count = Counter(o["category"] for o in objects)

    rgb_dir = scene_dir / "rgb"
    labels_dir = scene_dir / "labels"

    if not rgb_dir.exists() or not labels_dir.exists():
        return []

    image_files = sorted(rgb_dir.glob("*.png"))
    rows = []

    for img_path in image_files:
        idx = int(img_path.stem)
        label_path = labels_dir / f"{idx:06d}_label.pkl"
        if not label_path.exists():
            continue

        label = load_label(label_path)
        if label is None:
            continue

        translations = label.get("translations")
        if translations is None:
            continue

        # Map instance_id → translation (0-indexed in array)
        inst_to_trans = {}
        for obj in objects:
            iid = obj["instance_id"]
            arr_idx = iid - 1  # meta.txt is 1-indexed
            if arr_idx < len(translations):
                t = translations[arr_idx]
                if t is not None and len(t) == 3:
                    inst_to_trans[iid] = vec3(t)

        # Build relative image path (we copy/symlink images to a unified dir)
        rel_img = f"images/housecat6d/{scene_name}/{idx:06d}.png"

        # Generate all valid cross-category pairs
        valid_objects = [o for o in objects if o["instance_id"] in inst_to_trans]

        for i in range(len(valid_objects)):
            for j in range(i + 1, len(valid_objects)):
                o1 = valid_objects[i]
                o2 = valid_objects[j]

                # Filter: same category → "bottle vs bottle" is repetitive
                if o1["category"] == o2["category"]:
                    continue

                t1 = inst_to_trans[o1["instance_id"]]
                t2 = inst_to_trans[o2["instance_id"]]
                vec = [round(t2[k] - t1[k], 8) for k in range(3)]
                dist = round(l2(t1, t2), 8)

                answer = json.dumps({
                    "object_1_name": o1["category"],
                    "object_2_name": o2["category"],
                    "object_1_translation_m": t1,
                    "object_2_translation_m": t2,
                    "vector_object_1_to_2_m": vec,
                    "distance_m": dist,
                })

                rows.append({
                    "dataset_name": "housecat6d",
                    "scene_id": scene_name,
                    "image_id": idx,
                    "image_rel_path": rel_img,
                    "source_image_path": str(img_path),
                    "object_1_name": o1["category"],
                    "object_2_name": o2["category"],
                    "object_1_full_name": o1["full_name"],
                    "object_2_full_name": o2["full_name"],
                    "question": QUESTION_TEMPLATE.format(
                        obj1=o1["category"], obj2=o2["category"]
                    ),
                    "answer": answer,
                    "target_object_1_translation_m": t1,
                    "target_object_2_translation_m": t2,
                    "target_vector_object_1_to_2_m": vec,
                    "target_distance_m": dist,
                    "source_split": source_split,
                })

    return rows


def main():
    parser = argparse.ArgumentParser(description="Convert HouseCat6D to JSONL format")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/path/to/data/housecat6d_raw"),
        help="Directory containing extracted scene folders and obj_models",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/path/to/spatial-vector-prediction/housecat6d"),
        help="Output directory for JSONL and images",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Find all scene directories across splits
    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    raw = args.raw_dir
    # Training scenes: scene01-scene34
    for d in sorted(raw.iterdir()):
        if d.is_dir() and d.name.startswith("scene") and not d.name.startswith("scene_"):
            splits["train"].append((d, "train"))

    # Val scenes (subdirs may be named val_scene1, val_scene2, etc.)
    val_dir = raw / "val_scene"
    if val_dir.exists():
        for d in sorted(val_dir.iterdir()):
            if d.is_dir():
                splits["val"].append((d, "val"))

    # Test scenes (subdirs may be named test_scene1, test_scene2, etc.)
    test_dir = raw / "test_scene"
    if test_dir.exists():
        for d in sorted(test_dir.iterdir()):
            if d.is_dir():
                splits["test"].append((d, "test"))

    print(f"Found: {len(splits['train'])} train scenes, "
          f"{len(splits['val'])} val scenes, {len(splits['test'])} test scenes")

    all_rows = []
    stats = defaultdict(int)

    for split_name, scene_list in splits.items():
        for scene_dir, split in scene_list:
            scene_name = scene_dir.name
            print(f"  Converting {split_name}/{scene_name}...", end=" ", flush=True)
            rows = convert_scene(scene_dir, args.output_dir, scene_name, split)
            print(f"{len(rows)} pairs")
            all_rows.extend(rows)
            stats[split_name] += len(rows)
            stats["same_cat_filtered"] += 0  # tracked implicitly

    print(f"\nTotal pairs before filtering: {len(all_rows)}")
    print(f"  train: {stats['train']}")
    print(f"  val:   {stats['val']}")
    print(f"  test:  {stats['test']}")

    # Shuffle and assign IDs
    random.shuffle(all_rows)
    for i, r in enumerate(all_rows):
        r["id"] = i
        r["sample_id"] = i

    # Save
    out_path = args.output_dir / "housecat6d.jsonl"
    with open(out_path, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    print(f"\nSaved {len(all_rows)} samples → {out_path}")

    # Summary stats
    import statistics
    distances = [r["target_distance_m"] for r in all_rows]
    if distances:
        print(f"Distance: mean={statistics.mean(distances)*100:.1f}cm, "
              f"median={statistics.median(distances)*100:.1f}cm")

    # Check for same-category pairs (should be 0)
    same = sum(1 for r in all_rows if r["object_1_name"] == r["object_2_name"])
    print(f"Same-category pairs (should be 0): {same}")

    # Object name distribution
    from collections import Counter
    names = Counter(r["object_1_name"] for r in all_rows)
    names.update(r["object_2_name"] for r in all_rows)
    print("\nObject category distribution:")
    for cat, cnt in sorted(names.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {cnt}")


if __name__ == "__main__":
    main()
