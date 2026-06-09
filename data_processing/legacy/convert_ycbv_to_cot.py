#!/usr/bin/env python3
"""Convert YCBV JSONL questions to v5 CoT format (with camera K + think step by step)."""
import json
from pathlib import Path

PROJECT = Path("/path/to/spatial-vector-prediction")
SRC = PROJECT / "output_bop_valid_3000plus/annotations/ycbv_full.jsonl"
DST = PROJECT / "output_bop_valid_3000plus/annotations/ycbv_cot.jsonl"


def build_cot_question(obj1: str, obj2: str, camera_K: list) -> str:
    fx, fy = camera_K[0], camera_K[4]
    cx, cy = camera_K[2], camera_K[5]
    return (
        f"Camera intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}. "
        f"Think step by step: identify both objects in the image, estimate their 3D "
        f"positions in camera space using visual depth cues and the camera intrinsics, "
        f"then compute the spatial vector from \"{obj1}\" to \"{obj2}\". "
        f"Return your reasoning followed by a JSON object with keys: "
        f"object_1_name, object_2_name, object_1_translation_m, "
        f"object_2_translation_m, vector_object_1_to_2_m, distance_m."
    )


converted = 0
with SRC.open() as fin, DST.open("w") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        k = row.get("camera_K")
        if k and len(k) == 9:
            row["question"] = build_cot_question(
                row["object_1_name"], row["object_2_name"], k
            )
        fout.write(json.dumps(row) + "\n")
        converted += 1

print(f"Converted {converted} rows → {DST}")
