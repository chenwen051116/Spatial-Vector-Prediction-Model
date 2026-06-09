#!/usr/bin/env python3
"""
Process ALL 50,000 T-LESS train_pbr images → JSONL with all valid cross-category pairs.
Validation: skip objects that appear more than once per image (no replicates).
T-LESS has 30 industrial plastic objects (obj_01 through obj_30).
"""
import json, math
from pathlib import Path
from collections import defaultdict

PROJECT  = Path("/path/to/spatial-vector-prediction")
TLESS_ROOT = PROJECT / "downloaded_datasets/tless/extracted/train_pbr"
OUT        = PROJECT / "converted_datasets/tless/tless_full.jsonl"

# T-LESS obj_id → descriptive name (30 industrial plastic parts)
# Standard BOP T-LESS objects, named by shape/function
OBJ_ID_TO_NAME = {
    1:  "plastic cup A",
    2:  "plastic cup B",
    3:  "plastic ring A",
    4:  "plastic ring B",
    5:  "plastic disc A",
    6:  "plastic disc B",
    7:  "plastic cylinder A",
    8:  "plastic cylinder B",
    9:  "plastic cylinder C",
    10: "plastic tube A",
    11: "plastic tube B",
    12: "plastic tube C",
    13: "plastic hexagonal body A",
    14: "plastic hexagonal body B",
    15: "plastic hexagonal body C",
    16: "plastic cover A",
    17: "plastic cover B",
    18: "plastic cover C",
    19: "plastic bracket A",
    20: "plastic bracket B",
    21: "plastic bracket C",
    22: "plastic housing A",
    23: "plastic housing B",
    24: "plastic housing C",
    25: "plastic gear disc",
    26: "plastic conical part",
    27: "plastic flange A",
    28: "plastic flange B",
    29: "plastic frame A",
    30: "plastic frame B",
}

QUESTION_TEMPLATE = (
    'What is the spatial vector from "{obj1}" to "{obj2}" in camera space? '
    'Also provide both object coordinates. '
    'Return JSON only with keys: object_1_name, object_2_name, '
    'object_1_translation_m, object_2_translation_m, vector_object_1_to_2_m, distance_m.'
)

def vec3r(mm_list):
    return [round(mm_list[i] / 1000.0, 6) for i in range(3)]

def l2(a, b):
    return math.sqrt(sum((a[i] - b[i])**2 for i in range(3)))


sample_id = 0
total_images = 0
total_pairs = 0
skipped_missing = 0
skipped_no_pair = 0

scenes = sorted(TLESS_ROOT.iterdir())
print(f"Processing {len(scenes)} scenes in {TLESS_ROOT}")

with open(OUT, "w") as out_f:
    for scene_dir in scenes:
        if not scene_dir.is_dir():
            continue
        scene_name = scene_dir.name

        gt_path  = scene_dir / "scene_gt.json"
        cam_path = scene_dir / "scene_camera.json"
        if not gt_path.exists() or not cam_path.exists():
            continue

        gt  = json.loads(gt_path.read_text())
        cam = json.loads(cam_path.read_text())

        for img_id_str, anns in gt.items():
            img_id   = int(img_id_str)
            img_path = scene_dir / "rgb" / f"{img_id:06d}.jpg"
            if not img_path.exists():
                skipped_missing += 1
                continue

            cam_K = cam.get(img_id_str, {}).get("cam_K")

            # Validation: keep only objects with exactly 1 instance in this image
            # and that have a known real name
            obj_count = defaultdict(list)
            for ann in anns:
                oid = ann["obj_id"]
                if oid in OBJ_ID_TO_NAME:
                    obj_count[oid].append(ann)

            valid_objs = []
            for oid, ann_list in obj_count.items():
                if len(ann_list) == 1:   # no replicate
                    t_m = vec3r(ann_list[0]["cam_t_m2c"])
                    valid_objs.append({
                        "obj_id": oid,
                        "name": OBJ_ID_TO_NAME[oid],
                        "translation_m": t_m,
                    })

            if len(valid_objs) < 2:
                skipped_no_pair += 1
                continue

            total_images += 1
            img_rel = (
                f"downloaded_datasets/tless/extracted/train_pbr/"
                f"{scene_name}/rgb/{img_id:06d}.jpg"
            )

            pairs_this = 0
            for i in range(len(valid_objs)):
                for j in range(i + 1, len(valid_objs)):
                    o1 = valid_objs[i]
                    o2 = valid_objs[j]
                    # skip if same category name (shouldn't happen since obj_ids differ)
                    if o1["name"] == o2["name"]:
                        continue

                    t1  = o1["translation_m"]
                    t2  = o2["translation_m"]
                    vec = [round(t2[k] - t1[k], 6) for k in range(3)]
                    dist = round(l2(t1, t2), 6)

                    question = QUESTION_TEMPLATE.format(obj1=o1["name"], obj2=o2["name"])
                    answer = json.dumps({
                        "object_1_name": o1["name"],
                        "object_2_name": o2["name"],
                        "object_1_translation_m": t1,
                        "object_2_translation_m": t2,
                        "vector_object_1_to_2_m": vec,
                        "distance_m": dist,
                    })

                    row = {
                        "id": sample_id,
                        "sample_id": sample_id,
                        "dataset_name": "tless",
                        "scene_id": int(scene_name),
                        "image_id": img_id,
                        "image_rel_path": img_rel,
                        "source_image_path": str(PROJECT / img_rel),
                        "object_1_name": o1["name"],
                        "object_2_name": o2["name"],
                        "question": question,
                        "answer": answer,
                        "target_object_1_translation_m": t1,
                        "target_object_2_translation_m": t2,
                        "target_vector_object_1_to_2_m": vec,
                        "target_distance_m": dist,
                        "split": "train",
                        "camera_K": cam_K,
                    }
                    out_f.write(json.dumps(row) + "\n")
                    sample_id += 1
                    pairs_this += 1

            total_pairs += pairs_this

        if int(scene_name) % 10 == 0:
            print(
                f"  scene {scene_name}: {total_images} images, "
                f"{total_pairs} pairs so far"
            )

print(f"\nDone: {total_images} valid images → {total_pairs} pairs")
print(f"Skipped: {skipped_missing} missing images, {skipped_no_pair} images with <2 valid unique objects")
print(f"Output: {OUT}")
