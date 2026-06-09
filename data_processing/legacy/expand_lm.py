#!/usr/bin/env python3
"""
Download LM (LINEMOD) train_pbr and convert to JSONL pairs.
15 named everyday objects. BOP format, multi-object scenes.
Validation: skip objects appearing more than once per image.
"""
import json, math, time, threading, urllib.request, zipfile
from pathlib import Path
from collections import defaultdict

PROJECT  = Path("/path/to/spatial-vector-prediction")
SAVE_DIR = Path("/path/to/data/lm_bop")
ZIP_PATH = SAVE_DIR / "lm_train_pbr.zip"
URL      = "https://huggingface.co/datasets/bop-benchmark/lm/resolve/main/lm_train_pbr.zip"
OUT      = PROJECT / "converted_datasets/lm/lm_full.jsonl"
LOG      = PROJECT / "expand_lm.log"
CHUNKS   = 64
TOTAL_SIZE = 21797196200

# BOP LINEMOD obj_id → real name (standard mapping)
OBJ_ID_TO_NAME = {
    1:  "ape",
    2:  "benchvise",
    3:  "bowl",
    4:  "camera",
    5:  "can",
    6:  "cat",
    7:  "cup",
    8:  "driller",
    9:  "duck",
    10: "eggbox",
    11: "glue",
    12: "holepuncher",
    13: "iron",
    14: "lamp",
    15: "phone",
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
            already = chunk_path.stat().st_size if chunk_path.exists() else 0
            done_flag[chunk_id] = already
            time.sleep(wait)

def download():
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size == TOTAL_SIZE:
        log("lm_train_pbr.zip already complete")
        return
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = SAVE_DIR / "lm_train_pbr.zip.chunks"
    tmp_dir.mkdir(exist_ok=True)
    chunk_size = TOTAL_SIZE // CHUNKS
    chunks = []
    pos = 0
    for i in range(CHUNKS):
        end = pos + chunk_size - 1 if i < CHUNKS - 1 else TOTAL_SIZE - 1
        chunks.append((i, pos, end))
        pos = end + 1
    log(f"Downloading lm_train_pbr.zip: {TOTAL_SIZE/1e9:.1f} GB in {CHUNKS} chunks")
    done_flag = {i: 0 for i, *_ in chunks}
    threads = []
    for i, start, end in chunks:
        cp = tmp_dir / f"chunk_{i:04d}"
        t = threading.Thread(target=download_chunk,
                             args=(URL, cp, start, end, done_flag, i), daemon=True)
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
        log(f"lm: {total_done/1e9:.1f}/{TOTAL_SIZE/1e9:.1f} GB ({pct:.1f}%) "
            f"{speed/1e6:.1f} MB/s ETA {eta:.1f}h [{sum(t.is_alive() for t in threads)} threads]")
    for t in threads:
        t.join()
    missing = [i for i, s, e in chunks
               if not (tmp_dir / f"chunk_{i:04d}").exists()
               or (tmp_dir / f"chunk_{i:04d}").stat().st_size != e - s + 1]
    if missing:
        log(f"ERROR: {len(missing)} missing chunks")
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
        log(f"lm_train_pbr.zip DONE")
        import shutil; shutil.rmtree(tmp_dir)
    else:
        log("ERROR: final size mismatch")
        ZIP_PATH.unlink(missing_ok=True)

def process():
    log("Processing LM: extracting pairs...")
    EXTRACT_DIR = SAVE_DIR / "extracted"
    if not EXTRACT_DIR.exists() or not any(EXTRACT_DIR.iterdir()):
        log("Extracting zip...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(EXTRACT_DIR)
        log("Extraction done")

    # train_pbr structure: train_pbr/XXXXXX/scene_gt.json etc.
    train_pbr = EXTRACT_DIR / "train_pbr"
    if not train_pbr.exists():
        # zip might extract with dataset prefix
        candidates = list(EXTRACT_DIR.rglob("scene_gt.json"))
        if candidates:
            train_pbr = candidates[0].parent.parent
        else:
            log("ERROR: could not find train_pbr directory")
            return

    scenes = sorted(train_pbr.iterdir())
    log(f"Found {len(scenes)} scenes")
    OUT.parent.mkdir(parents=True, exist_ok=True)

    sample_id = 0; total_images = 0; total_pairs = 0; skipped = 0

    # Create symlink for relative image paths
    symlink = PROJECT / "lm_bop"
    if not symlink.exists():
        symlink.symlink_to(SAVE_DIR)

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
                img_id = int(img_id_str)
                img_path = scene_dir / "rgb" / f"{img_id:06d}.jpg"
                if not img_path.exists():
                    img_path = scene_dir / "rgb" / f"{img_id:06d}.png"
                if not img_path.exists():
                    skipped += 1
                    continue

                cam_K = cam.get(img_id_str, {}).get("cam_K")
                obj_count = defaultdict(list)
                for ann in anns:
                    oid = ann["obj_id"]
                    if oid in OBJ_ID_TO_NAME:
                        obj_count[oid].append(ann)

                valid_objs = []
                for oid, ann_list in obj_count.items():
                    if len(ann_list) == 1:
                        t_m = vec3r(ann_list[0]["cam_t_m2c"])
                        if t_m[2] > 0:  # must be in front of camera
                            valid_objs.append({"name": OBJ_ID_TO_NAME[oid], "translation_m": t_m})

                if len(valid_objs) < 2:
                    skipped += 1
                    continue

                total_images += 1
                rel = img_path.relative_to(SAVE_DIR)
                img_rel = f"lm_bop/{rel}"

                for i in range(len(valid_objs)):
                    for j in range(i + 1, len(valid_objs)):
                        o1, o2 = valid_objs[i], valid_objs[j]
                        if o1["name"] == o2["name"]:
                            continue
                        t1, t2 = o1["translation_m"], o2["translation_m"]
                        vec  = [round(t2[k] - t1[k], 6) for k in range(3)]
                        dist = round(l2(t1, t2), 6)
                        q = QUESTION_TEMPLATE.format(obj1=o1["name"], obj2=o2["name"])
                        a = json.dumps({"object_1_name": o1["name"], "object_2_name": o2["name"],
                                        "object_1_translation_m": t1, "object_2_translation_m": t2,
                                        "vector_object_1_to_2_m": vec, "distance_m": dist})
                        out_f.write(json.dumps({
                            "id": sample_id, "sample_id": sample_id,
                            "dataset_name": "lm", "scene_id": int(scene_name),
                            "image_id": img_id, "image_rel_path": img_rel,
                            "source_image_path": str(img_path),
                            "object_1_name": o1["name"], "object_2_name": o2["name"],
                            "question": q, "answer": a,
                            "target_object_1_translation_m": t1,
                            "target_object_2_translation_m": t2,
                            "target_vector_object_1_to_2_m": vec,
                            "target_distance_m": dist,
                            "split": "train", "camera_K": cam_K,
                        }) + "\n")
                        sample_id += 1; total_pairs += 1

            if int(scene_name) % 10 == 0:
                log(f"  scene {scene_name}: {total_images} images, {total_pairs} pairs")

    log(f"LM done: {total_images} images → {total_pairs} pairs → {OUT}")
    log(f"Skipped: {skipped} images")

if __name__ == "__main__":
    download()
    process()
