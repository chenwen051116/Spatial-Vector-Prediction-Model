#!/usr/bin/env python3
"""
process_bop.py — Unified BOP -> spatial-vector JSONL converter.

Turns any BOP-format 6D-pose dataset into the (image, question, answer) training
format used in this project. For every image it enumerates all ordered pairs of
objects that appear *exactly once* (to avoid naming ambiguity) and have positive
depth (Z > 0), then emits the camera-frame translation of each object, the vector
between them, and their Euclidean distance.

This single program replaces the per-dataset `expand_*.py` scripts (kept under
`legacy/` for reference). It has no hardcoded paths — point it at a BOP root with
the standard layout:

    <bop_root>/
        <split>/                 e.g. train_pbr, train_real, test
            000001/              scene directory
                scene_gt.json
                scene_camera.json
                rgb/000000.png   (or .jpg)
        models/ or models_eval/
            models_info.json     (optional, used for names if no map shipped)

Object-id -> human name maps for the 8 datasets used in this project ship in
`object_names.json`. For a new dataset, pass `--names my_names.json`
({"<obj_id>": "<name>", ...}) or rely on `models_info.json` names.

Example
-------
    python process_bop.py --dataset ycbv \
        --bop-root /data/ycbv_bop/extracted \
        --split test \
        --out out/ycbv_full.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

QUESTION_TEMPLATE = (
    'What is the spatial vector from "{obj1}" to "{obj2}" in camera space? '
    'Also provide both object coordinates. '
    'Return JSON only with keys: object_1_name, object_2_name, '
    'object_1_translation_m, object_2_translation_m, vector_object_1_to_2_m, distance_m.'
)

HERE = Path(__file__).resolve().parent


def vec3_m(mm_list, scale):
    """Convert a 3-vector to metres with the given scale and round to 6 dp."""
    return [round(mm_list[i] * scale, 6) for i in range(3)]


def l2(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def load_names(dataset: str, names_path: str | None, bop_root: Path) -> dict[int, str]:
    """Resolve obj_id -> name. Priority: --names file > shipped map > models_info.json."""
    # 1. explicit override
    if names_path:
        raw = json.loads(Path(names_path).read_text())
        return {int(k): v for k, v in raw.items()}
    # 2. shipped map
    shipped = HERE / "object_names.json"
    if shipped.exists():
        allmaps = json.loads(shipped.read_text())
        if dataset in allmaps:
            return {int(k): v for k, v in allmaps[dataset].items()}
    # 3. models_info.json (BOP sometimes carries a "name"/"readable" field)
    for sub in ("models", "models_eval", "models_cad"):
        mi = bop_root / sub / "models_info.json"
        if mi.exists():
            info = json.loads(mi.read_text())
            out = {}
            for k, v in info.items():
                nm = (v or {}).get("name") or (v or {}).get("readable")
                if nm:
                    out[int(k)] = nm
            if out:
                return out
    return {}


def find_image(rgb_dir: Path, img_id: int) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg"):
        p = rgb_dir / f"{img_id:06d}{ext}"
        if p.exists():
            return p
    hits = list(rgb_dir.glob(f"{img_id:06d}.*"))
    return hits[0] if hits else None


def process(args) -> None:
    bop_root = Path(args.bop_root).resolve()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    names = load_names(args.dataset, args.names, bop_root)
    if not names and not args.allow_generic_names:
        sys.exit(
            f"No object-name map for '{args.dataset}'. Pass --names <file.json>, "
            f"ensure object_names.json/models_info.json has it, or use "
            f"--allow-generic-names (not recommended: hurts training)."
        )
    scale = args.unit_scale  # mm -> m default 0.001

    search_root = bop_root / args.split if args.split else bop_root
    if not search_root.exists():
        search_root = bop_root  # split may already be included in --bop-root
    gt_files = sorted(search_root.rglob("scene_gt.json"))
    if not gt_files:
        sys.exit(f"No scene_gt.json found under {search_root}")
    print(f"[{args.dataset}] {len(gt_files)} scenes under {search_root}", flush=True)

    n_img = n_pair = sample_id = 0
    img_prefix = args.image_prefix.rstrip("/") if args.image_prefix else None

    with open(out_path, "w") as out_f:
        for gt_file in gt_files:
            scene_dir = gt_file.parent
            cam_file = scene_dir / "scene_camera.json"
            rgb_dir = scene_dir / "rgb"
            if not rgb_dir.exists():
                rgb_dir = next((d for d in (scene_dir / "gray", scene_dir) if d.exists()), scene_dir)
            try:
                scene_id = int(scene_dir.name)
            except ValueError:
                scene_id = 0

            gt = json.loads(gt_file.read_text())
            cam = json.loads(cam_file.read_text()) if cam_file.exists() else {}

            for img_id_str, anns in gt.items():
                img_id = int(img_id_str)
                img_file = find_image(rgb_dir, img_id)
                if img_file is None:
                    continue
                cam_K = cam.get(img_id_str, {}).get("cam_K")

                # keep only objects that appear exactly once (and are named)
                by_id = defaultdict(list)
                for ann in anns:
                    oid = ann["obj_id"]
                    if names and oid not in names:
                        continue
                    by_id[oid].append(ann)

                objs = []
                for oid, lst in by_id.items():
                    if len(lst) != 1:
                        continue
                    t = vec3_m(lst[0]["cam_t_m2c"], scale)
                    if args.require_positive_z and t[2] <= 0:
                        continue
                    objs.append({"name": names.get(oid, f"obj_{oid:06d}"), "t": t})

                if len(objs) < 2:
                    continue
                n_img += 1

                if img_prefix is not None:
                    rel = f"{img_prefix}/{img_file.relative_to(bop_root)}"
                else:
                    rel = str(img_file.relative_to(bop_root))

                pairs_this_img = 0
                for i in range(len(objs)):
                    for j in range(i + 1, len(objs)):
                        o1, o2 = objs[i], objs[j]
                        if o1["name"] == o2["name"]:
                            continue
                        t1, t2 = o1["t"], o2["t"]
                        vec = [round(t2[k] - t1[k], 6) for k in range(3)]
                        dist = round(l2(t1, t2), 6)
                        q = QUESTION_TEMPLATE.format(obj1=o1["name"], obj2=o2["name"])
                        a = json.dumps({
                            "object_1_name": o1["name"], "object_2_name": o2["name"],
                            "object_1_translation_m": t1, "object_2_translation_m": t2,
                            "vector_object_1_to_2_m": vec, "distance_m": dist,
                        })
                        out_f.write(json.dumps({
                            "id": sample_id, "sample_id": sample_id,
                            "dataset_name": args.dataset,
                            "scene_id": scene_id, "image_id": img_id,
                            "image_rel_path": rel,
                            "source_image_path": str(img_file),
                            "object_1_name": o1["name"], "object_2_name": o2["name"],
                            "question": q, "answer": a,
                            "target_object_1_translation_m": t1,
                            "target_object_2_translation_m": t2,
                            "target_vector_object_1_to_2_m": vec,
                            "target_distance_m": dist,
                            "split": args.split or "train", "camera_K": cam_K,
                        }) + "\n")
                        sample_id += 1
                        n_pair += 1
                        pairs_this_img += 1
                        if args.max_pairs_per_image and pairs_this_img >= args.max_pairs_per_image:
                            break
                    if args.max_pairs_per_image and pairs_this_img >= args.max_pairs_per_image:
                        break

    print(f"[{args.dataset}] done: {n_img} images -> {n_pair} pairs -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True,
                    help="dataset key (ycbv, lm, hb, tless, hope, handal, hot3d, housecat6d, ...)")
    ap.add_argument("--bop-root", required=True, help="path to the extracted BOP dataset root")
    ap.add_argument("--out", required=True, help="output .jsonl path")
    ap.add_argument("--split", default="", help="subdir to scan (train_pbr, train_real, test); "
                                                "empty = scan --bop-root directly")
    ap.add_argument("--names", default=None, help="JSON {obj_id: name} override")
    ap.add_argument("--unit-scale", type=float, default=0.001,
                    help="cam_t_m2c -> metres scale. BOP standard is mm so 0.001 (default). "
                         "HOT3D stores metres: use 1.0")
    ap.add_argument("--image-prefix", default=None,
                    help="prepend this to image_rel_path (e.g. a symlink name your trainer expects)")
    ap.add_argument("--max-pairs-per-image", type=int, default=0,
                    help="cap pairs emitted per image (0 = no cap)")
    ap.add_argument("--require-positive-z", dest="require_positive_z", action="store_true", default=True)
    ap.add_argument("--allow-negative-z", dest="require_positive_z", action="store_false")
    ap.add_argument("--allow-generic-names", action="store_true",
                    help="proceed with obj_NNNNNN names if no map is found")
    process(ap.parse_args())


if __name__ == "__main__":
    main()
