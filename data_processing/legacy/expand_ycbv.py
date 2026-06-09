#!/usr/bin/env python3
"""
Download full ycbv_test_all.zip and process ALL 20,738 images
→ JSONL with all valid cross-category pairs.
"""
import json, math, os, time, threading, urllib.request, zipfile
from pathlib import Path
from collections import defaultdict

PROJECT  = Path("/path/to/spatial-vector-prediction")
SAVE_DIR = Path("/path/to/data/ycbv_bop")
ZIP_PATH = SAVE_DIR / "ycbv_test_all.zip"
URL      = "https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_test_all.zip"
OUT      = PROJECT / "output_bop_valid_3000plus/annotations/ycbv_full.jsonl"
LOG      = PROJECT / "expand_ycbv.log"
CHUNKS   = 64
TOTAL_SIZE = 14969383039  # from summary.json

# YCBV obj_id → name (BOP standard)
# Standard BOP YCBV object ID → name mapping (21 YCB-Video objects)
OBJ_ID_TO_NAME = {
    1:  "master chef can",
    2:  "cracker box",
    3:  "sugar box",
    4:  "tomato soup can",
    5:  "mustard bottle",
    6:  "tuna fish can",
    7:  "pudding box",
    8:  "gelatin box",
    9:  "potted meat can",
    10: "banana",
    11: "pitcher base",
    12: "bleach cleanser",
    13: "bowl",
    14: "mug",
    15: "power drill",
    16: "wood block",
    17: "scissors",
    18: "large marker",
    19: "large clamp",
    20: "extra large clamp",
    21: "foam brick",
}

QUESTION_TEMPLATE = (
    'What is the spatial vector from "{obj1}" to "{obj2}" in camera space? '
    'Also provide both object coordinates. '
    'Return JSON only with keys: object_1_name, object_2_name, '
    'object_1_translation_m, object_2_translation_m, vector_object_1_to_2_m, distance_m.'
)

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def vec3r(mm_list):
    return [round(mm_list[i] / 1000.0, 6) for i in range(3)]

def l2(a, b):
    return math.sqrt(sum((a[i] - b[i])**2 for i in range(3)))


def download_chunk(url, chunk_path, start, end, done_flag, chunk_id):
    expected = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == expected:
        done_flag[chunk_id] = expected
        return True
    # Resume from already-downloaded bytes
    already = chunk_path.stat().st_size if chunk_path.exists() else 0
    attempt = 0
    while True:
        try:
            resume_start = start + already
            headers = {"Range": f"bytes={resume_start}-{end}"}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                with open(chunk_path, "ab" if already > 0 else "wb") as f:
                    while True:
                        buf = resp.read(1 << 17)
                        if not buf:
                            break
                        f.write(buf)
                        already += len(buf)
                        done_flag[chunk_id] = already
            got = chunk_path.stat().st_size
            if got == expected:
                return True
            already = got
            raise ValueError(f"size mismatch: got {got}, expected {expected}")
        except Exception as e:
            attempt += 1
            wait = min(2 ** attempt, 60)
            log(f"  chunk {chunk_id} attempt {attempt} failed: {e} — retry in {wait}s")
            # keep partial file for next resume attempt
            already = chunk_path.stat().st_size if chunk_path.exists() else 0
            done_flag[chunk_id] = already
            time.sleep(wait)


def download_ycbv():
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size == TOTAL_SIZE:
        log("ycbv_test_all.zip already complete, skipping download")
        return

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = SAVE_DIR / "ycbv_test_all.zip.chunks"
    tmp_dir.mkdir(exist_ok=True)

    chunk_size = TOTAL_SIZE // CHUNKS
    chunks = []
    pos = 0
    for i in range(CHUNKS):
        end = pos + chunk_size - 1 if i < CHUNKS - 1 else TOTAL_SIZE - 1
        chunks.append((i, pos, end))
        pos = end + 1

    log(f"Downloading ycbv_test_all.zip: {TOTAL_SIZE/1e9:.1f} GB in {CHUNKS} chunks")

    done_flag = {i: 0 for i, *_ in chunks}
    threads = []
    for i, start, end in chunks:
        chunk_path = tmp_dir / f"chunk_{i:04d}"
        t = threading.Thread(
            target=download_chunk,
            args=(URL, chunk_path, start, end, done_flag, i),
            daemon=True,
        )
        threads.append(t)
        t.start()

    t0 = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(10)
        for i, start, end in chunks:
            cp = tmp_dir / f"chunk_{i:04d}"
            if cp.exists():
                done_flag[i] = cp.stat().st_size
        total_done = sum(done_flag.values())
        elapsed = time.time() - t0
        speed = total_done / elapsed if elapsed else 0
        pct = total_done / TOTAL_SIZE * 100
        eta = (TOTAL_SIZE - total_done) / speed / 3600 if speed > 0 else 0
        alive = sum(t.is_alive() for t in threads)
        log(f"ycbv: {total_done/1e9:.1f}/{TOTAL_SIZE/1e9:.1f} GB ({pct:.1f}%) "
            f"{speed/1e6:.1f} MB/s ETA {eta:.1f}h [{alive} threads]")

    for t in threads:
        t.join()

    missing = [i for i, start, end in chunks
               if not (tmp_dir / f"chunk_{i:04d}").exists()
               or (tmp_dir / f"chunk_{i:04d}").stat().st_size != end - start + 1]
    if missing:
        log(f"ERROR: {len(missing)} missing chunks: {missing[:5]}")
        return

    log("Concatenating chunks...")
    with open(ZIP_PATH, "wb") as out:
        for i, start, end in chunks:
            cp = tmp_dir / f"chunk_{i:04d}"
            with open(cp, "rb") as f:
                while True:
                    buf = f.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)

    if ZIP_PATH.stat().st_size == TOTAL_SIZE:
        log(f"ycbv_test_all.zip DONE ({TOTAL_SIZE/1e9:.1f} GB)")
        import shutil
        shutil.rmtree(tmp_dir)
    else:
        log(f"ERROR: final size mismatch")
        ZIP_PATH.unlink(missing_ok=True)


def process_ycbv():
    log("Processing YCBV: extracting all pairs from zip...")
    EXTRACT_DIR = SAVE_DIR / "extracted"

    if not EXTRACT_DIR.exists() or not any(EXTRACT_DIR.iterdir()):
        log("Extracting zip...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(EXTRACT_DIR)
        log("Extraction done")

    # YCBV BOP structure: test/XXXXXX/scene_gt.json, scene_camera.json, rgb/XXXXXX.png
    # The test-all has all scenes including 48-59 and others
    scene_dirs = sorted([d for d in EXTRACT_DIR.rglob("scene_gt.json")])
    log(f"Found {len(scene_dirs)} scene_gt.json files")

    sample_id = 0
    total_images = 0
    total_pairs = 0

    # Create symlink so image_rel_path works relative to PROJECT
    symlink = PROJECT / "ycbv_bop"
    if not symlink.exists():
        symlink.symlink_to(SAVE_DIR)

    with open(OUT, "w") as out_f:
        for gt_file in scene_dirs:
            scene_dir = gt_file.parent
            cam_file = scene_dir / "scene_camera.json"
            rgb_dir  = scene_dir / "rgb"
            if not cam_file.exists() or not rgb_dir.exists():
                continue

            # Infer scene_id from path
            try:
                scene_id = int(scene_dir.name)
            except ValueError:
                scene_id = 0

            gt  = json.loads(gt_file.read_text())
            cam = json.loads(cam_file.read_text())

            for img_id_str, anns in gt.items():
                img_id = int(img_id_str)
                # YCBV uses 6-digit zero-padded
                img_file = rgb_dir / f"{img_id:06d}.png"
                if not img_file.exists():
                    continue

                cam_K = cam.get(img_id_str, {}).get("cam_K")

                # Unique obj per image
                obj_count = defaultdict(list)
                for ann in anns:
                    oid = ann["obj_id"]
                    if oid in OBJ_ID_TO_NAME:
                        obj_count[oid].append(ann)

                valid_objs = []
                for oid, ann_list in obj_count.items():
                    if len(ann_list) == 1:
                        t_m = vec3r(ann_list[0]["cam_t_m2c"])
                        valid_objs.append({
                            "name": OBJ_ID_TO_NAME[oid],
                            "translation_m": t_m,
                        })

                if len(valid_objs) < 2:
                    continue

                total_images += 1
                # image_rel_path relative to PROJECT via symlink ycbv_bop → SAVE_DIR
                # img_file is inside SAVE_DIR/extracted/...
                rel_to_save = img_file.relative_to(SAVE_DIR)
                img_rel = f"ycbv_bop/{rel_to_save}"

                for i in range(len(valid_objs)):
                    for j in range(i + 1, len(valid_objs)):
                        o1, o2 = valid_objs[i], valid_objs[j]
                        if o1["name"] == o2["name"]:
                            continue
                        t1, t2 = o1["translation_m"], o2["translation_m"]
                        vec  = [round(t2[k] - t1[k], 6) for k in range(3)]
                        dist = round(l2(t1, t2), 6)
                        q = QUESTION_TEMPLATE.format(obj1=o1["name"], obj2=o2["name"])
                        a = json.dumps({
                            "object_1_name": o1["name"], "object_2_name": o2["name"],
                            "object_1_translation_m": t1, "object_2_translation_m": t2,
                            "vector_object_1_to_2_m": vec, "distance_m": dist,
                        })
                        out_f.write(json.dumps({
                            "id": sample_id, "sample_id": sample_id,
                            "dataset_name": "ycbv",
                            "scene_id": scene_id, "image_id": img_id,
                            "image_rel_path": img_rel,
                            "source_image_path": str(img_file),
                            "object_1_name": o1["name"], "object_2_name": o2["name"],
                            "question": q, "answer": a,
                            "target_object_1_translation_m": t1,
                            "target_object_2_translation_m": t2,
                            "target_vector_object_1_to_2_m": vec,
                            "target_distance_m": dist,
                            "split": "train", "camera_K": cam_K,
                        }) + "\n")
                        sample_id += 1
                        total_pairs += 1

            log(f"  scene {scene_id}: {total_images} images, {total_pairs} pairs so far")

    log(f"YCBV done: {total_images} images → {total_pairs} pairs → {OUT}")


if __name__ == "__main__":
    download_ycbv()
    process_ycbv()
