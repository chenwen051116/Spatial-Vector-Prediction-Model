#!/usr/bin/env python3
"""
Download HOPE (Household Objects for Pose Estimation) train_pbr and convert to JSONL pairs.
28 toy grocery objects with real product names. BOP format.
Validation: skip objects appearing more than once per image.

HOPE train_pbr is a split zip (3 parts):
  hope_train_pbr.z01  42.95 GB  (part 1)
  hope_train_pbr.z02  42.95 GB  (part 2)
  hope_train_pbr.zip  15.19 GB  (part 3 / last, contains central directory)
"""
import json, math, time, threading, urllib.request, subprocess
from pathlib import Path
from collections import defaultdict

PROJECT  = Path("/path/to/spatial-vector-prediction")
SAVE_DIR = Path("/path/to/data/hope_bop")
OUT      = PROJECT / "converted_datasets/hope/hope_full.jsonl"
LOG      = PROJECT / "expand_hope.log"
CHUNKS   = 64

BASE_URL = "https://huggingface.co/datasets/bop-benchmark/hope/resolve/main"

# All 3 parts of the split zip (must all be downloaded for extraction)
PARTS = [
    ("hope_train_pbr.z01", f"{BASE_URL}/hope_train_pbr.z01", 42949672960),
    ("hope_train_pbr.z02", f"{BASE_URL}/hope_train_pbr.z02", 42949672960),
    ("hope_train_pbr.zip", f"{BASE_URL}/hope_train_pbr.zip", 15190966162),
]

# HOPE obj_id → real grocery product name (from dataset_info.md)
OBJ_ID_TO_NAME = {
    1:  "AlphabetSoup",
    2:  "BBQSauce",
    3:  "Butter",
    4:  "Cherries",
    5:  "ChocolatePudding",
    6:  "Cookies",
    7:  "Corn",
    8:  "CreamCheese",
    9:  "GranolaBars",
    10: "GreenBeans",
    11: "Ketchup",
    12: "Macaroni and Cheese",
    13: "Mayo",
    14: "Milk",
    15: "Mushrooms",
    16: "Mustard",
    17: "OrangeJuice",
    18: "Parmesan",
    19: "Peaches",
    20: "Peas and Carrots",
    21: "Pineapple",
    22: "Popcorn",
    23: "Raisins",
    24: "SaladDressing",
    25: "Spaghetti",
    26: "TomatoSauce",
    27: "Tuna",
    28: "Yogurt",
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

def download_part(name, url, total_size):
    """Download one part of the split zip using chunked HTTP range requests."""
    part_path = SAVE_DIR / name
    if part_path.exists() and part_path.stat().st_size == total_size:
        log(f"  {name}: already complete ({total_size/1e9:.1f} GB)")
        return True
    tmp_dir = SAVE_DIR / f"{name}.chunks"
    tmp_dir.mkdir(exist_ok=True)
    chunk_size = total_size // CHUNKS
    chunks = []
    pos = 0
    for i in range(CHUNKS):
        end = pos + chunk_size - 1 if i < CHUNKS - 1 else total_size - 1
        chunks.append((i, pos, end))
        pos = end + 1
    log(f"  {name}: {total_size/1e9:.1f} GB in {CHUNKS} chunks")
    done_flag = {i: 0 for i, *_ in chunks}
    threads = []
    for i, start, end in chunks:
        cp = tmp_dir / f"chunk_{i:04d}"
        t = threading.Thread(target=download_chunk,
                             args=(url, cp, start, end, done_flag, i), daemon=True)
        threads.append(t)
        t.start()
    t0 = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        for i, start, end in chunks:
            cp = tmp_dir / f"chunk_{i:04d}"
            if cp.exists():
                done_flag[i] = cp.stat().st_size
        total_done = sum(done_flag.values())
        elapsed = time.time() - t0
        speed = total_done / elapsed if elapsed else 0
        pct = total_done / total_size * 100
        eta = (total_size - total_done) / speed / 3600 if speed > 0 else 0
        alive = sum(t.is_alive() for t in threads)
        log(f"  {name}: {total_done/1e9:.1f}/{total_size/1e9:.1f} GB "
            f"({pct:.1f}%) {speed/1e6:.1f} MB/s ETA {eta:.1f}h [{alive} threads]")
    for t in threads:
        t.join()
    missing = [i for i, s, e in chunks
               if not (tmp_dir / f"chunk_{i:04d}").exists()
               or (tmp_dir / f"chunk_{i:04d}").stat().st_size != e - s + 1]
    if missing:
        log(f"  ERROR: {len(missing)} missing chunks in {name}")
        return False
    log(f"  Concatenating {name}...")
    with open(part_path, "wb") as out:
        for i, start, end in chunks:
            cp = tmp_dir / f"chunk_{i:04d}"
            with open(cp, "rb") as f:
                while True:
                    buf = f.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
    if part_path.stat().st_size == total_size:
        log(f"  {name} DONE ({total_size/1e9:.1f} GB)")
        import shutil; shutil.rmtree(tmp_dir)
        return True
    else:
        log(f"  ERROR: {name} size mismatch")
        part_path.unlink(missing_ok=True)
        return False

def download():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    total_gb = sum(sz for _, _, sz in PARTS) / 1e9
    log(f"Downloading HOPE split zip: {len(PARTS)} parts, {total_gb:.1f} GB total")
    for name, url, size in PARTS:
        ok = download_part(name, url, size)
        if not ok:
            log(f"FAILED to download {name}, aborting")
            return False
    log("All parts downloaded successfully")
    return True

def process():
    log("Processing HOPE: extracting pairs...")
    EXTRACT_DIR = SAVE_DIR / "extracted"
    ZIP_PATH = SAVE_DIR / "hope_train_pbr.zip"
    if not EXTRACT_DIR.exists() or not any(EXTRACT_DIR.iterdir()):
        log("Extracting split zip with unzip...")
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        # unzip handles split zips when .z01, .z02, .zip are all in the same directory
        result = subprocess.run(
            ["unzip", "-o", str(ZIP_PATH), "-d", str(EXTRACT_DIR)],
            capture_output=True, text=True, cwd=str(SAVE_DIR)
        )
        if result.returncode != 0:
            log(f"unzip failed (code {result.returncode}): {result.stderr[:500]}")
            log("Trying cat+unzip approach...")
            # Fallback: concatenate parts into single zip
            combined = SAVE_DIR / "hope_train_pbr_combined.zip"
            if not combined.exists():
                log("Concatenating parts...")
                with open(combined, "wb") as out:
                    for name, _, _ in PARTS:
                        part = SAVE_DIR / name
                        log(f"  appending {name} ({part.stat().st_size/1e9:.1f} GB)...")
                        with open(part, "rb") as f:
                            while True:
                                buf = f.read(1 << 20)
                                if not buf:
                                    break
                                out.write(buf)
                log(f"Combined zip: {combined.stat().st_size/1e9:.1f} GB")
            result2 = subprocess.run(
                ["unzip", "-o", str(combined), "-d", str(EXTRACT_DIR)],
                capture_output=True, text=True
            )
            if result2.returncode != 0:
                log(f"Combined unzip also failed: {result2.stderr[:500]}")
                return
        log("Extraction done")

    # Direct path — avoid rglob over 1.8M files
    train_pbr = EXTRACT_DIR / "train_pbr"
    if not train_pbr.exists() or not any(train_pbr.iterdir()):
        log("ERROR: train_pbr not found in extracted dir")
        return
    scenes = sorted(train_pbr.iterdir())
    log(f"Found {len(scenes)} scenes")
    OUT.parent.mkdir(parents=True, exist_ok=True)

    symlink = PROJECT / "hope_bop"
    if not symlink.exists():
        symlink.symlink_to(SAVE_DIR)

    sample_id = 0; total_images = 0; total_pairs = 0; skipped = 0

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
                        if t_m[2] > 0:
                            valid_objs.append({"name": OBJ_ID_TO_NAME[oid], "translation_m": t_m})

                if len(valid_objs) < 2:
                    skipped += 1
                    continue

                total_images += 1
                rel = img_path.relative_to(SAVE_DIR)
                img_rel = f"hope_bop/{rel}"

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
                            "dataset_name": "hope", "scene_id": int(scene_name),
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

    log(f"HOPE done: {total_images} images → {total_pairs} pairs → {OUT}")
    log(f"Skipped: {skipped} images")

if __name__ == "__main__":
    ok = download()
    if ok:
        process()
