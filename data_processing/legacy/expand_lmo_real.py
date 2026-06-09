#!/usr/bin/env python3
"""
Download LMO (Linemod-Occlusion) real test images from BOP and convert to v6 JSONL format.

LMO is the multi-object occlusion variant of Linemod — 8 LM objects appear together
in real tabletop images (~1214 frames from a continuous video sequence).
Regular LM test has only 1 object per image so cannot make pairs; LMO is the right split.

Deduplication: the test sequence is a continuous video (robot/camera moving slowly).
We stride every STRIDE frames to remove temporally redundant samples, then also
discard frames where camera pose barely changed (object translation delta < MIN_DELTA_M).

Output: v6 format JSONL with CoT questions/answers + camera intrinsics.
"""

import json, math, time, threading, urllib.request, zipfile
from pathlib import Path
from collections import defaultdict

PROJECT   = Path("/path/to/spatial-vector-prediction")
SAVE_DIR  = Path("/path/to/data/lmo_bop")
OUT       = PROJECT / "converted_datasets/lmo/lmo_real_test_v6.jsonl"
LOG       = PROJECT / "expand_lmo_real.log"

BASE_URL  = "https://huggingface.co/datasets/bop-benchmark/lmo/resolve/main"
FILES = [
    ("lmo_test_all.zip", f"{BASE_URL}/lmo_test_all.zip"),
]

CHUNKS    = 16
STRIDE    = 5       # keep every Nth frame to remove temporal redundancy
MIN_DELTA_M = 0.01  # skip frame if all objects moved < 1cm vs last kept frame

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


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def vec3r(mm_list):
    return [round(mm_list[i] / 1000.0, 6) for i in range(3)]


def l2(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def get_remote_size(url):
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length", 0))
    except Exception as e:
        log(f"  HEAD {url} failed: {e}")
        return 0


def download_chunk(url, chunk_path, start, end, done_flag, chunk_id):
    expected = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == expected:
        done_flag[chunk_id] = expected
        return
    already = chunk_path.stat().st_size if chunk_path.exists() else 0
    attempt = 0
    while True:
        try:
            headers = {"Range": f"bytes={start + already}-{end}"}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                with open(chunk_path, "ab" if already else "wb") as f:
                    while True:
                        buf = resp.read(1 << 17)
                        if not buf:
                            break
                        f.write(buf)
                        already += len(buf)
                        done_flag[chunk_id] = already
            if chunk_path.stat().st_size == expected:
                return
            raise ValueError(f"size mismatch: got {chunk_path.stat().st_size}")
        except Exception as e:
            attempt += 1
            wait = min(2 ** attempt, 60)
            log(f"  chunk {chunk_id} attempt {attempt} failed: {e} — retry in {wait}s")
            already = chunk_path.stat().st_size if chunk_path.exists() else 0
            done_flag[chunk_id] = already
            time.sleep(wait)


def download_file(fname, url):
    dest = SAVE_DIR / fname
    total = get_remote_size(url)
    if not total:
        log(f"ERROR: could not determine size of {fname}")
        return False
    if dest.exists() and dest.stat().st_size == total:
        log(f"{fname} already complete ({total/1e6:.1f} MB)")
        return True

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = SAVE_DIR / f"{fname}.chunks"
    tmp_dir.mkdir(exist_ok=True)

    chunk_size = total // CHUNKS
    chunks = []
    pos = 0
    for i in range(CHUNKS):
        end = pos + chunk_size - 1 if i < CHUNKS - 1 else total - 1
        chunks.append((i, pos, end))
        pos = end + 1

    log(f"Downloading {fname}: {total/1e6:.1f} MB in {CHUNKS} chunks")
    done_flag = {i: 0 for i, *_ in chunks}
    threads = []
    for i, start, end in chunks:
        cp = tmp_dir / f"chunk_{i:04d}"
        t = threading.Thread(
            target=download_chunk,
            args=(url, cp, start, end, done_flag, i),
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
        pct = total_done / total * 100
        eta = (total - total_done) / speed if speed > 0 else 0
        log(f"  {fname}: {total_done/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%) "
            f"{speed/1e6:.1f} MB/s ETA {eta:.0f}s")

    for t in threads:
        t.join()

    log(f"Concatenating {fname} chunks...")
    with open(dest, "wb") as out:
        for i, start, end in chunks:
            cp = tmp_dir / f"chunk_{i:04d}"
            with open(cp, "rb") as f:
                while True:
                    buf = f.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)

    if dest.stat().st_size == total:
        log(f"{fname} done")
        import shutil; shutil.rmtree(tmp_dir)
        return True
    else:
        log(f"ERROR: {fname} size mismatch after concat")
        dest.unlink(missing_ok=True)
        return False


def extract_zip(zip_path, extract_dir):
    log(f"Extracting {zip_path.name} → {extract_dir}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for idx, member in enumerate(members):
            dest = extract_dir / member
            if member.endswith("/"):
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                continue
            with zf.open(member) as src, open(dest, "wb") as dst:
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    dst.write(buf)
            if idx % 500 == 0:
                log(f"  extracted {idx}/{len(members)}")
    log("Extraction done")


def build_question(obj1, obj2, cam_K):
    fx, fy = cam_K[0], cam_K[4]
    cx, cy = cam_K[2], cam_K[5]
    return (
        f"Camera intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}. "
        f"Think step by step: identify both objects in the image, estimate their 3D "
        f"positions in camera space using visual depth cues and the camera intrinsics, "
        f"then compute the spatial vector from \"{obj1}\" to \"{obj2}\". "
        f"Return your reasoning followed by a JSON object with keys: "
        f"object_1_name, object_2_name, object_1_translation_m, "
        f"object_2_translation_m, vector_object_1_to_2_m, distance_m."
    )


def build_answer(obj1, obj2, t1, t2, vec, dist, cam_K):
    fx, fy = cam_K[0], cam_K[4]
    cx, cy = cam_K[2], cam_K[5]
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


def scene_changed(prev_objs, curr_objs, min_delta):
    """Return True if any object moved >= min_delta metres vs last kept frame."""
    if prev_objs is None:
        return True
    for oid, t_curr in curr_objs.items():
        t_prev = prev_objs.get(oid)
        if t_prev is None:
            return True
        if l2(t_curr, t_prev) >= min_delta:
            return True
    return False


def process(extract_dir):
    log("Processing LMO real test → v6 JSONL...")

    # LMO test lives under lmo/test/ after extraction
    test_root = extract_dir / "lmo" / "test"
    if not test_root.exists():
        # some zips extract directly
        candidates = list(extract_dir.rglob("scene_gt.json"))
        if not candidates:
            log("ERROR: cannot find scene_gt.json — check extraction")
            return
        test_root = candidates[0].parent.parent
        log(f"  found test root: {test_root}")

    scene_dirs = sorted(d for d in test_root.iterdir() if d.is_dir())
    log(f"Found {len(scene_dirs)} test scene(s)")

    # Create symlink so image_rel_path works from project root
    symlink = PROJECT / "lmo_bop"
    if not symlink.exists():
        symlink.symlink_to(SAVE_DIR)

    OUT.parent.mkdir(parents=True, exist_ok=True)

    sample_id = 0
    total_images = 0
    total_pairs = 0
    skipped_stride = 0
    skipped_static = 0
    skipped_few_objs = 0

    with open(OUT, "w") as out_f:
        for scene_dir in scene_dirs:
            gt_path  = scene_dir / "scene_gt.json"
            cam_path = scene_dir / "scene_camera.json"
            if not gt_path.exists() or not cam_path.exists():
                continue

            gt  = json.loads(gt_path.read_text())
            cam = json.loads(cam_path.read_text())

            # Sort image IDs numerically
            img_ids = sorted(gt.keys(), key=lambda x: int(x))
            scene_id = int(scene_dir.name)

            prev_obj_positions = None
            frame_counter = 0

            for img_id_str in img_ids:
                img_id = int(img_id_str)

                # --- stride filter ---
                if frame_counter % STRIDE != 0:
                    frame_counter += 1
                    skipped_stride += 1
                    continue
                frame_counter += 1

                anns = gt[img_id_str]
                cam_info = cam.get(img_id_str, {})
                cam_K = cam_info.get("cam_K")
                if not cam_K:
                    continue

                # Find image file
                img_path = scene_dir / "rgb" / f"{img_id:06d}.png"
                if not img_path.exists():
                    img_path = scene_dir / "rgb" / f"{img_id:06d}.jpg"
                if not img_path.exists():
                    continue

                # Collect valid objects (unique per image, positive depth)
                obj_count = defaultdict(list)
                for ann in anns:
                    oid = ann["obj_id"]
                    if oid in OBJ_ID_TO_NAME:
                        obj_count[oid].append(ann)

                curr_obj_positions = {}
                valid_objs = []
                for oid, ann_list in obj_count.items():
                    if len(ann_list) != 1:
                        continue
                    t_m = vec3r(ann_list[0]["cam_t_m2c"])
                    if t_m[2] <= 0:
                        continue
                    curr_obj_positions[oid] = t_m
                    valid_objs.append({"id": oid, "name": OBJ_ID_TO_NAME[oid], "t": t_m})

                if len(valid_objs) < 2:
                    skipped_few_objs += 1
                    continue

                # --- static scene filter ---
                if not scene_changed(prev_obj_positions, curr_obj_positions, MIN_DELTA_M):
                    skipped_static += 1
                    continue

                prev_obj_positions = curr_obj_positions
                total_images += 1

                rel = img_path.relative_to(SAVE_DIR)
                img_rel = f"lmo_bop/{rel}"

                for i in range(len(valid_objs)):
                    for j in range(i + 1, len(valid_objs)):
                        o1, o2 = valid_objs[i], valid_objs[j]
                        if o1["name"] == o2["name"]:
                            continue
                        t1, t2 = o1["t"], o2["t"]
                        vec  = [round(t2[k] - t1[k], 6) for k in range(3)]
                        dist = round(l2(t1, t2), 6)

                        question = build_question(o1["name"], o2["name"], cam_K)
                        answer   = build_answer(o1["name"], o2["name"], t1, t2, vec, dist, cam_K)

                        out_f.write(json.dumps({
                            "id": sample_id,
                            "sample_id": sample_id,
                            "dataset_name": "lmo",
                            "scene_id": scene_id,
                            "image_id": img_id,
                            "image_rel_path": img_rel,
                            "source_image_path": str(img_path),
                            "object_1_name": o1["name"],
                            "object_2_name": o2["name"],
                            "question": question,
                            "answer": answer,
                            "target_object_1_translation_m": t1,
                            "target_object_2_translation_m": t2,
                            "target_vector_object_1_to_2_m": vec,
                            "target_distance_m": dist,
                            "split": "real_test",
                            "camera_K": cam_K,
                        }) + "\n")
                        sample_id += 1
                        total_pairs += 1

    log(f"Done:")
    log(f"  Images kept : {total_images}")
    log(f"  Pairs written: {total_pairs}")
    log(f"  Skipped (stride={STRIDE}): {skipped_stride}")
    log(f"  Skipped (static <{MIN_DELTA_M}m): {skipped_static}")
    log(f"  Skipped (< 2 objects): {skipped_few_objs}")
    log(f"  Output: {OUT}")


if __name__ == "__main__":
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: download
    for fname, url in FILES:
        dest = SAVE_DIR / fname
        if not (dest.exists() and dest.stat().st_size > 0):
            ok = download_file(fname, url)
            if not ok:
                log(f"FATAL: failed to download {fname}")
                raise SystemExit(1)
        else:
            remote_size = get_remote_size(url)
            if remote_size and dest.stat().st_size != remote_size:
                log(f"Re-downloading {fname} (size mismatch)")
                dest.unlink()
                download_file(fname, url)
            else:
                log(f"{fname} already present ({dest.stat().st_size/1e6:.1f} MB)")

    # Step 2: extract
    extract_dir = SAVE_DIR / "extracted"
    # Check if test images are already extracted
    base_marker = extract_dir / "lmo" / "test"
    if not base_marker.exists():
        # lmo_test_all.zip contains both images and annotations
        extract_zip(SAVE_DIR / "lmo_test_all.zip", extract_dir)
    else:
        log(f"Already extracted: {extract_dir}")

    # Step 3: convert
    process(extract_dir)
