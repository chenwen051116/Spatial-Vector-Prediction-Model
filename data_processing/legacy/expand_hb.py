#!/usr/bin/env python3
"""
Process ALL 50,000 HB train_pbr images → JSONL with all valid cross-category pairs.
Uses the same standard format as the other fixed datasets.
"""
import json, math
from pathlib import Path
from collections import defaultdict

PROJECT = Path("/path/to/spatial-vector-prediction")
HB_ROOT = PROJECT / "downloaded_datasets/hb/extracted/train_pbr"
OUT     = PROJECT / "converted_datasets/hb/hb_full.jsonl"

# Obj_id → name mapping (derived from existing data cross-reference)
OBJ_ID_TO_NAME = {
    1:  "brick",
    2:  "coffee mug",
    4:  "juice carton",
    6:  "orange",
    7:  "power drill",
    11: "toothpaste",
    12: "toy car",
    15: "jar",
    16: "cup",
    17: "camera",
    20: "box",
    21: "book",
    22: "banana",
    23: "remote control",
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
skipped_images = 0

scenes = sorted(HB_ROOT.iterdir())
print(f"Processing {len(scenes)} scenes in {HB_ROOT}")

with open(OUT, "w") as out_f:
    for scene_dir in scenes:
        if not scene_dir.is_dir():
            continue
        scene_name = scene_dir.name  # e.g. 000000

        gt_path  = scene_dir / "scene_gt.json"
        cam_path = scene_dir / "scene_camera.json"
        if not gt_path.exists() or not cam_path.exists():
            continue

        gt  = json.loads(gt_path.read_text())
        cam = json.loads(cam_path.read_text())

        for img_id_str, anns in gt.items():
            img_id = int(img_id_str)
            img_path = scene_dir / "rgb" / f"{img_id:06d}.jpg"
            if not img_path.exists():
                skipped_images += 1
                continue

            cam_K = cam.get(img_id_str, {}).get("cam_K")

            # Filter to known objects, one instance per obj_id
            obj_count = defaultdict(list)
            for ann in anns:
                oid = ann["obj_id"]
                if oid in OBJ_ID_TO_NAME:
                    obj_count[oid].append(ann)

            # Keep only obj_ids that appear exactly once
            valid_objs = []
            for oid, ann_list in obj_count.items():
                if len(ann_list) == 1:
                    ann = ann_list[0]
                    t_m = vec3r(ann["cam_t_m2c"])
                    valid_objs.append({
                        "obj_id": oid,
                        "name": OBJ_ID_TO_NAME[oid],
                        "translation_m": t_m,
                    })

            total_images += 1
            img_rel = f"downloaded_datasets/hb/extracted/train_pbr/{scene_name}/rgb/{img_id:06d}.jpg"

            pairs_this_image = 0
            for i in range(len(valid_objs)):
                for j in range(i + 1, len(valid_objs)):
                    o1 = valid_objs[i]
                    o2 = valid_objs[j]
                    # Skip same category
                    if o1["name"] == o2["name"]:
                        continue

                    t1 = o1["translation_m"]
                    t2 = o2["translation_m"]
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
                        "dataset_name": "hb",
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
                    pairs_this_image += 1

            total_pairs += pairs_this_image

        if int(scene_name) % 10 == 0:
            print(f"  scene {scene_name}: {total_images} images, {total_pairs} pairs so far")

print(f"\nDone: {total_images} images → {total_pairs} pairs")
print(f"Skipped {skipped_images} missing images")
print(f"Output: {OUT}")
