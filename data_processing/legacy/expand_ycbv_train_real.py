#!/usr/bin/env python3
"""
Download ycbv_train_real.z01 + ycbv_train_real.zip (scenes 0-47, real captures),
concatenate into a single file, extract with custom spanning-zip extractor,
then convert to JSONL.

Parts:
  ycbv_train_real.z01   48,318,382,080 bytes  (part 1 — needs downloading)
  ycbv_train_real.zip   27,397,427,516 bytes  (part 2 — already downloaded)
"""
import json, math, os, time, threading, urllib.request, struct, zlib
from pathlib import Path
from collections import defaultdict

PROJECT    = Path("/path/to/spatial-vector-prediction")
SAVE_DIR   = Path("/path/to/data/ycbv_bop")
LOG        = PROJECT / "expand_ycbv_train_real.log"
OUT        = PROJECT / "output_bop_valid_3000plus/annotations/ycbv_train_real_full.jsonl"

BASE_URL   = "https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main"
PARTS = [
    ("ycbv_train_real.z01", f"{BASE_URL}/ycbv_train_real.z01", 48318382080),
    ("ycbv_train_real.zip", f"{BASE_URL}/ycbv_train_real.zip", 27404732247),
]
DISK_OFFSETS = [0, 48318382080]

COMBINED_PATH = SAVE_DIR / "ycbv_train_real_combined.bin"
EXTRACT_DIR   = SAVE_DIR / "extracted_train_real"
CHUNKS        = 64

OBJ_ID_TO_NAME = {
    1: "master chef can", 2: "cracker box", 3: "sugar box",
    4: "tomato soup can", 5: "mustard bottle", 6: "tuna fish can",
    7: "pudding box", 8: "gelatin box", 9: "potted meat can",
    10: "banana", 11: "pitcher base", 12: "bleach cleanser",
    13: "bowl", 14: "mug", 15: "power drill", 16: "wood block",
    17: "scissors", 18: "large marker", 19: "large clamp",
    20: "extra large clamp", 21: "foam brick",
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
    return math.sqrt(sum((a[i]-b[i])**2 for i in range(3)))


# ── Downloader ────────────────────────────────────────────────────────────────

def download_chunk(url, chunk_path, start, end, done_flag, chunk_id):
    expected = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == expected:
        done_flag[chunk_id] = expected
        return True
    already = chunk_path.stat().st_size if chunk_path.exists() else 0
    attempt = 0
    while True:
        try:
            headers = {"Range": f"bytes={start+already}-{end}"}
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
            if chunk_path.stat().st_size == expected:
                return True
            raise ValueError(f"size mismatch")
        except Exception as e:
            attempt += 1
            wait = min(2 ** attempt, 60)
            log(f"  chunk {chunk_id} attempt {attempt} failed: {e} — retry in {wait}s")
            already = chunk_path.stat().st_size if chunk_path.exists() else 0
            done_flag[chunk_id] = already
            time.sleep(wait)


def download_part(fname, url, total_size):
    dest = SAVE_DIR / fname
    if dest.exists() and dest.stat().st_size == total_size:
        log(f"{fname} already complete, skipping")
        return
    tmp_dir = SAVE_DIR / f"{fname}.chunks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = total_size // CHUNKS
    chunks = []
    pos = 0
    for i in range(CHUNKS):
        end = pos + chunk_size - 1 if i < CHUNKS - 1 else total_size - 1
        chunks.append((i, pos, end))
        pos = end + 1
    log(f"Downloading {fname}: {total_size/1e9:.2f} GB in {CHUNKS} chunks")
    done_flag = {i: 0 for i, *_ in chunks}
    threads = []
    for i, start, end in chunks:
        t = threading.Thread(
            target=download_chunk,
            args=(url, tmp_dir / f"chunk_{i:04d}", start, end, done_flag, i),
            daemon=True,
        )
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
        log(f"  {fname}: {total_done/1e9:.1f}/{total_size/1e9:.1f} GB ({pct:.1f}%) "
            f"{speed/1e6:.1f} MB/s ETA {eta:.1f}h [{alive} threads]")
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
    if dest.stat().st_size == total_size:
        log(f"{fname} done ({total_size/1e9:.2f} GB)")
        import shutil; shutil.rmtree(tmp_dir)
    else:
        log(f"ERROR: {fname} size mismatch"); dest.unlink(missing_ok=True)


# ── Spanning-ZIP extractor ────────────────────────────────────────────────────

def find_cd(fh, filesize):
    fh.seek(filesize - 131072)
    tail = fh.read(131072)
    loc_pos = tail.rfind(b'PK\x06\x07')
    if loc_pos == -1:
        raise ValueError("EOCD64 locator not found")
    loc_abs = (filesize - 131072) + loc_pos
    fh.seek(loc_abs + 4)
    eocd64_disk   = struct.unpack('<I', fh.read(4))[0]
    eocd64_offset = struct.unpack('<Q', fh.read(8))[0]
    abs_eocd64 = DISK_OFFSETS[eocd64_disk] + eocd64_offset
    fh.seek(abs_eocd64 + 20)
    disk_cd    = struct.unpack('<I', fh.read(4))[0]
    fh.seek(abs_eocd64 + 32)
    n_entries  = struct.unpack('<Q', fh.read(8))[0]
    cd_size    = struct.unpack('<Q', fh.read(8))[0]
    cd_off_rel = struct.unpack('<Q', fh.read(8))[0]
    abs_cd = DISK_OFFSETS[disk_cd] + cd_off_rel
    return abs_cd, cd_size, n_entries

def parse_cd(fh, abs_cd, cd_size, n_entries):
    fh.seek(abs_cd)
    data = fh.read(cd_size)
    pos = seen = 0
    while pos < len(data) - 4 and seen < n_entries:
        if data[pos:pos+4] != b'PK\x01\x02':
            pos += 1; continue
        method     = struct.unpack_from('<H', data, pos+10)[0]
        crc32      = struct.unpack_from('<I', data, pos+16)[0]
        comp_sz    = struct.unpack_from('<I', data, pos+20)[0]
        uncomp_sz  = struct.unpack_from('<I', data, pos+24)[0]
        fn_len     = struct.unpack_from('<H', data, pos+28)[0]
        ex_len     = struct.unpack_from('<H', data, pos+30)[0]
        cm_len     = struct.unpack_from('<H', data, pos+32)[0]
        disk_start = struct.unpack_from('<H', data, pos+34)[0]
        local_off  = struct.unpack_from('<I', data, pos+42)[0]
        fname = data[pos+46:pos+46+fn_len].decode('utf-8', errors='replace')
        extra = data[pos+46+fn_len:pos+46+fn_len+ex_len]
        if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF or \
           local_off == 0xFFFFFFFF or disk_start == 0xFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                tag = struct.unpack_from('<H', extra, ep)[0]
                esz = struct.unpack_from('<H', extra, ep+2)[0]
                if tag == 0x0001:
                    ef = extra[ep+4:ep+4+esz]; efp = 0
                    if uncomp_sz == 0xFFFFFFFF and efp+8 <= esz:
                        uncomp_sz = struct.unpack_from('<Q', ef, efp)[0]; efp += 8
                    if comp_sz == 0xFFFFFFFF and efp+8 <= esz:
                        comp_sz = struct.unpack_from('<Q', ef, efp)[0]; efp += 8
                    if local_off == 0xFFFFFFFF and efp+8 <= esz:
                        local_off = struct.unpack_from('<Q', ef, efp)[0]; efp += 8
                    if disk_start == 0xFFFF and efp+4 <= esz:
                        disk_start = struct.unpack_from('<I', ef, efp)[0]; efp += 4
                ep += 4 + esz
        yield (fname, disk_start, local_off, comp_sz, uncomp_sz, method, crc32)
        pos += 46 + fn_len + ex_len + cm_len
        seen += 1

def extract_entry(fh, fname, disk, local_off, comp_sz, uncomp_sz, method, dest):
    if fname.endswith('/'):
        (dest / fname).mkdir(parents=True, exist_ok=True)
        return True
    out_path = dest / fname
    if out_path.exists() and out_path.stat().st_size == uncomp_sz:
        return True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    abs_local = DISK_OFFSETS[disk] + local_off
    fh.seek(abs_local)
    if fh.read(4) != b'PK\x03\x04':
        return False
    fh.seek(abs_local + 26)
    fn_l = struct.unpack('<H', fh.read(2))[0]
    ex_l = struct.unpack('<H', fh.read(2))[0]
    fh.seek(abs_local + 30 + fn_l + ex_l)
    try:
        raw = fh.read(comp_sz)
        data = raw if method == 0 else zlib.decompress(raw, -15)
        with open(out_path, 'wb') as f:
            f.write(data)
        return True
    except Exception as e:
        log(f"  ERROR {fname}: {e}")
        out_path.unlink(missing_ok=True)
        return False

def extract_spanning_zip():
    filesize = COMBINED_PATH.stat().st_size
    log(f"Combined: {filesize/1e9:.2f} GB")
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(COMBINED_PATH, 'rb') as fh:
        log("Locating central directory...")
        abs_cd, cd_size, n_entries = find_cd(fh, filesize)
        log(f"CD at {abs_cd/1e9:.2f} GB, {n_entries:,} entries")
        entries = list(parse_cd(fh, abs_cd, cd_size, n_entries))
        log(f"Parsed {len(entries):,} entries — sorting by disk position...")
        entries.sort(key=lambda e: DISK_OFFSETS[e[1]] + e[2])
        ok = skip = fail = 0
        t0 = time.time()
        for idx, (fname, disk, local_off, comp_sz, uncomp_sz, method, crc32) in enumerate(entries):
            if fname.endswith('/'):
                (EXTRACT_DIR / fname).mkdir(parents=True, exist_ok=True)
                skip += 1; continue
            if extract_entry(fh, fname, disk, local_off, comp_sz, uncomp_sz, method, EXTRACT_DIR):
                ok += 1
            else:
                fail += 1
            if (ok + fail) % 5000 == 0 and (ok + fail) > 0:
                elapsed = time.time() - t0
                rate = ok / elapsed
                eta = (len(entries) - idx) / rate / 3600 if rate > 0 else 0
                log(f"  [{idx+1}/{len(entries)}] ok={ok} fail={fail} ETA {eta:.1f}h")
    log(f"Extraction done: {ok} ok, {fail} failed, {skip} dirs")


# ── JSONL conversion ──────────────────────────────────────────────────────────

def process():
    log("Converting to JSONL...")
    scene_dirs = sorted(EXTRACT_DIR.rglob("scene_gt.json"))
    log(f"Found {len(scene_dirs)} scenes")

    symlink = PROJECT / "ycbv_bop_train_real"
    if not symlink.exists():
        symlink.symlink_to(EXTRACT_DIR)

    sample_id = total_images = total_pairs = 0

    with open(OUT, "w") as out_f:
        for gt_file in scene_dirs:
            scene_dir = gt_file.parent
            cam_file  = scene_dir / "scene_camera.json"
            rgb_dir   = scene_dir / "rgb"
            if not cam_file.exists() or not rgb_dir.exists():
                continue
            try:
                scene_id = int(scene_dir.name)
            except ValueError:
                scene_id = 0

            gt  = json.loads(gt_file.read_text())
            cam = json.loads(cam_file.read_text())

            for img_id_str, anns in gt.items():
                img_id   = int(img_id_str)
                img_file = rgb_dir / f"{img_id:06d}.png"
                if not img_file.exists():
                    img_file = rgb_dir / f"{img_id:06d}.jpg"
                if not img_file.exists():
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
                        if t_m[2] <= 0:
                            continue
                        valid_objs.append({"name": OBJ_ID_TO_NAME[oid], "translation_m": t_m})

                if len(valid_objs) < 2:
                    continue

                total_images += 1
                rel = img_file.relative_to(EXTRACT_DIR)
                img_rel = f"ycbv_bop_train_real/{rel}"

                for i in range(len(valid_objs)):
                    for j in range(i+1, len(valid_objs)):
                        o1, o2 = valid_objs[i], valid_objs[j]
                        if o1["name"] == o2["name"]:
                            continue
                        t1, t2 = o1["translation_m"], o2["translation_m"]
                        vec  = [round(t2[k]-t1[k], 6) for k in range(3)]
                        dist = round(l2(t1, t2), 6)
                        q = QUESTION_TEMPLATE.format(obj1=o1["name"], obj2=o2["name"])
                        a = json.dumps({
                            "object_1_name": o1["name"], "object_2_name": o2["name"],
                            "object_1_translation_m": t1, "object_2_translation_m": t2,
                            "vector_object_1_to_2_m": vec, "distance_m": dist,
                        })
                        out_f.write(json.dumps({
                            "id": sample_id, "sample_id": sample_id,
                            "dataset_name": "ycbv", "scene_id": scene_id, "image_id": img_id,
                            "image_rel_path": img_rel, "source_image_path": str(img_file),
                            "object_1_name": o1["name"], "object_2_name": o2["name"],
                            "question": q, "answer": a,
                            "target_object_1_translation_m": t1,
                            "target_object_2_translation_m": t2,
                            "target_vector_object_1_to_2_m": vec,
                            "target_distance_m": dist,
                            "split": "train_real", "camera_K": cam_K,
                        }) + "\n")
                        sample_id += 1; total_pairs += 1

            log(f"  scene {scene_id}: {total_images} images, {total_pairs} pairs so far")

    log(f"Done: {total_images} images → {total_pairs} pairs → {OUT}")


if __name__ == "__main__":
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: download z01 (zip already downloaded)
    fname, url, size = PARTS[0]
    download_part(fname, url, size)

    # Step 2: verify zip part size
    zip_path = SAVE_DIR / "ycbv_train_real.zip"
    actual = zip_path.stat().st_size if zip_path.exists() else 0
    expected = PARTS[1][2]
    if actual != expected:
        log(f"WARNING: zip size {actual} != expected {expected} — re-downloading")
        download_part(*PARTS[1])

    # Step 3: concatenate into combined file
    if not COMBINED_PATH.exists() or \
       COMBINED_PATH.stat().st_size != sum(p[2] for p in PARTS):
        log("Concatenating z01 + zip into combined file...")
        total = sum(p[2] for p in PARTS)
        written = 0
        with open(COMBINED_PATH, "wb") as out:
            for fname, _, size in PARTS:
                part = SAVE_DIR / fname
                log(f"  appending {fname} ({size/1e9:.2f} GB)...")
                with open(part, "rb") as f:
                    while True:
                        buf = f.read(1 << 22)  # 4 MB
                        if not buf: break
                        out.write(buf)
                        written += len(buf)
                        if written % (1 << 30) == 0:
                            log(f"    {written/1e9:.1f}/{total/1e9:.1f} GB written")
        log(f"Combined file ready: {COMBINED_PATH.stat().st_size/1e9:.2f} GB")
    else:
        log("Combined file already exists, skipping concatenation")

    # Step 4: extract
    already = list(EXTRACT_DIR.rglob("scene_gt.json")) if EXTRACT_DIR.exists() else []
    if len(already) < 48:
        extract_spanning_zip()
    else:
        log(f"Already extracted ({len(already)} scenes found), skipping")

    # Step 5: convert to JSONL
    process()
