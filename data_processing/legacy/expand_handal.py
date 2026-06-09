#!/usr/bin/env python3
"""
Download HANDAL train_pbr and convert to JSONL pairs.
40 manipulable objects (hammers, ladles, measuring cups, power drills,
spatulas, strainers, whisks). BOP format.
Validation: skip objects appearing more than once per image.

HANDAL train_pbr is a split zip (2 parts):
  handal_train_pbr.z01  48.32 GB  (part 1)
  handal_train_pbr.zip  26.17 GB  (part 2 / last, contains central directory)
"""
import json, math, time, threading, urllib.request, subprocess, struct, zlib
from pathlib import Path
from collections import defaultdict

PROJECT  = Path("/path/to/spatial-vector-prediction")
SAVE_DIR = Path("/path/to/data/handal_bop")
OUT      = Path("/path/to/data/converted_datasets/handal/handal_full.jsonl")
LOG      = PROJECT / "expand_handal.log"
CHUNKS   = 64

BASE_URL = "https://huggingface.co/datasets/bop-benchmark/handal/resolve/main"

PARTS = [
    ("handal_train_pbr.z01", f"{BASE_URL}/handal_train_pbr.z01", 48318382080),
    ("handal_train_pbr.zip", f"{BASE_URL}/handal_train_pbr.zip", 26170216286),
]

# Cumulative byte offset of each disk in the concatenated file
DISK_OFFSETS = [0, 48318382080]

# HANDAL obj_id → category name (40 objects, 7 categories)
# Based on dimension analysis from models_info.json:
#   1-9:   Hammers  (sz ~330-410mm, elongated with head)
#   10-13: Ladles   (sz ~313-320mm, narrower head)
#   14-19: Measuring Cups (sz ~116-173mm, stacked sizes)
#   20-25: Strainers (sz ~219-228mm, flat and wide)
#   26-30: Spatulas  (sz ~258-322mm, thin flat)
#   31-34: Power Drills (sz ~256-397mm, large blocky)
#   35-40: Whisks   (sz ~238-311mm, round cross-section)
OBJ_ID_TO_NAME = {
    1:  "Hammer_1",
    2:  "Hammer_2",
    3:  "Hammer_3",
    4:  "Hammer_4",
    5:  "Hammer_5",
    6:  "Hammer_6",
    7:  "Hammer_7",
    8:  "Hammer_8",
    9:  "Hammer_9",
    10: "Ladle_1",
    11: "Ladle_2",
    12: "Ladle_3",
    13: "Ladle_4",
    14: "MeasuringCup_1",
    15: "MeasuringCup_2",
    16: "MeasuringCup_3",
    17: "MeasuringCup_4",
    18: "MeasuringCup_5",
    19: "MeasuringCup_6",
    20: "Strainer_1",
    21: "Strainer_2",
    22: "Strainer_3",
    23: "Strainer_4",
    24: "Strainer_5",
    25: "Strainer_6",
    26: "Spatula_1",
    27: "Spatula_2",
    28: "Spatula_3",
    29: "Spatula_4",
    30: "Spatula_5",
    31: "PowerDrill_1",
    32: "PowerDrill_2",
    33: "PowerDrill_3",
    34: "PowerDrill_4",
    35: "Whisk_1",
    36: "Whisk_2",
    37: "Whisk_3",
    38: "Whisk_4",
    39: "Whisk_5",
    40: "Whisk_6",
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
    log(f"Downloading HANDAL split zip: {len(PARTS)} parts, {total_gb:.1f} GB total")
    for name, url, size in PARTS:
        ok = download_part(name, url, size)
        if not ok:
            log(f"FAILED to download {name}, aborting")
            return False
    log("All parts downloaded successfully")
    return True

# ── Custom spanning-ZIP extractor (2 disks) ──────────────────────────────────

def find_cd(fh, filesize):
    """Return (abs_cd_offset, cd_size, n_entries) using ZIP64 EOCD."""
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
            pos += 1
            continue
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
    sig = fh.read(4)
    if sig != b'PK\x03\x04':
        log(f"  WARN: bad LFH at {abs_local} for {fname}: {sig.hex()}")
        return False
    fh.seek(abs_local + 26)
    fn_l = struct.unpack('<H', fh.read(2))[0]
    ex_l = struct.unpack('<H', fh.read(2))[0]
    fh.seek(abs_local + 30 + fn_l + ex_l)
    try:
        raw = fh.read(comp_sz)
        if method == 0:
            data = raw
        elif method == 8:
            data = zlib.decompress(raw, -15)
        else:
            log(f"  WARN: unsupported method={method} for {fname}")
            return False
        with open(out_path, 'wb') as f:
            f.write(data)
        return True
    except Exception as e:
        log(f"  ERROR {fname}: {e}")
        out_path.unlink(missing_ok=True)
        return False

def extract_spanning_zip(combined_path, extract_to):
    log("=== HANDAL spanning-zip custom extractor ===")
    filesize = combined_path.stat().st_size
    log(f"Combined: {filesize/1e9:.2f} GB")
    extract_to.mkdir(parents=True, exist_ok=True)
    with open(combined_path, 'rb') as fh:
        log("Locating central directory...")
        abs_cd, cd_size, n_entries = find_cd(fh, filesize)
        log(f"CD at {abs_cd} ({abs_cd/1e9:.2f} GB), {cd_size/1e6:.0f} MB, {n_entries:,} entries")
        log("Parsing central directory...")
        entries = list(parse_cd(fh, abs_cd, cd_size, n_entries))
        log(f"Parsed {len(entries):,} entries")
        log("Sorting entries by disk position for sequential reads...")
        entries.sort(key=lambda e: DISK_OFFSETS[e[1]] + e[2])
        log("Starting extraction...")
        ok = skip = fail = 0
        t0 = time.time()
        for idx, (fname, disk, local_off, comp_sz, uncomp_sz, method, crc32) in enumerate(entries):
            if fname.endswith('/'):
                (extract_to / fname).mkdir(parents=True, exist_ok=True)
                skip += 1
                continue
            success = extract_entry(fh, fname, disk, local_off, comp_sz, uncomp_sz, method, extract_to)
            if success:
                ok += 1
            else:
                fail += 1
            if (idx + 1) % 10000 == 0:
                elapsed = time.time() - t0
                rate = (idx + 1) / elapsed if elapsed else 1
                eta_h = (len(entries) - idx - 1) / rate / 3600
                log(f"  {idx+1:,}/{len(entries):,} ({(idx+1)/len(entries)*100:.1f}%) "
                    f"ok={ok:,} fail={fail} | {rate:.0f} files/s | ETA {eta_h:.1f}h")
    log(f"Extraction done: {ok:,} extracted, {skip} dirs, {fail} failed")
    return fail == 0

# ── Concatenate parts ─────────────────────────────────────────────────────────

def concatenate_parts(combined_path):
    if combined_path.exists():
        expected = sum(sz for _, _, sz in PARTS)
        if combined_path.stat().st_size == expected:
            log(f"Combined file already exists ({expected/1e9:.2f} GB)")
            return True
        combined_path.unlink()
    log("Concatenating parts into combined zip...")
    with open(combined_path, 'wb') as out:
        for name, _, sz in PARTS:
            part = SAVE_DIR / name
            log(f"  appending {name} ({sz/1e9:.1f} GB)...")
            with open(part, 'rb') as f:
                while True:
                    buf = f.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
    got = combined_path.stat().st_size
    expected = sum(sz for _, _, sz in PARTS)
    if got == expected:
        log(f"Combined: {got/1e9:.2f} GB")
        return True
    log(f"ERROR: combined size {got} != expected {expected}")
    return False

# ── Conversion ────────────────────────────────────────────────────────────────

def process():
    log("Processing HANDAL: extracting pairs...")
    EXTRACT_DIR = SAVE_DIR / "extracted"
    COMBINED    = SAVE_DIR / "handal_train_pbr_combined.zip"

    if not EXTRACT_DIR.exists() or not any(EXTRACT_DIR.iterdir()):
        # Try system unzip first (fast if it supports spanning)
        zip_path = SAVE_DIR / "handal_train_pbr.zip"
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        log("Trying system unzip...")
        result = subprocess.run(
            ["unzip", "-o", str(zip_path), "-d", str(EXTRACT_DIR)],
            capture_output=True, text=True, cwd=str(SAVE_DIR)
        )
        if result.returncode != 0:
            log(f"unzip failed (code {result.returncode}): {result.stderr[:300]}")
            log("Falling back to custom spanning-zip extractor...")
            ok = concatenate_parts(COMBINED)
            if not ok:
                return
            ok = extract_spanning_zip(COMBINED, EXTRACT_DIR)
            if not ok:
                log("Extraction had failures — check log")
        else:
            log("System unzip succeeded")

    # Find train_pbr directory
    train_pbr = EXTRACT_DIR / "train_pbr"
    if not train_pbr.exists():
        # Try one level deeper
        for sub in EXTRACT_DIR.iterdir():
            candidate = sub / "train_pbr"
            if candidate.exists():
                train_pbr = candidate
                break
    if not train_pbr.exists() or not any(train_pbr.iterdir()):
        log(f"ERROR: train_pbr not found in {EXTRACT_DIR}")
        return

    scenes = sorted(train_pbr.iterdir())
    log(f"Found {len(scenes)} scenes")
    OUT.parent.mkdir(parents=True, exist_ok=True)

    symlink = PROJECT / "handal_bop"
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
                img_rel = f"handal_bop/{rel}"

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
                            "dataset_name": "handal", "scene_id": int(scene_name),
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

    log(f"HANDAL done: {total_images} images → {total_pairs} pairs → {OUT}")
    log(f"Skipped: {skipped} images")

if __name__ == "__main__":
    ok = download()
    if ok:
        process()
