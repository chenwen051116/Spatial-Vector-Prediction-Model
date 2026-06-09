#!/usr/bin/env python3
"""Combine BOP and NOCS Real275 datasets for joint training."""

import json
import shutil
from pathlib import Path
from typing import Any

def merge_datasets(output_dir: Path) -> None:
    """Merge BOP and NOCS training/validation data."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Paths
    bop_data_dir = Path("qwen3_vl_spatial/data")
    nocs_data_dir = Path("data_nocs_real275_2500")
    bop_dataset_root = Path("output_bop_valid_3000plus")
    nocs_dataset_root = Path("data_nocs_real275_2500")
    
    print(f"BOP data dir: {bop_data_dir}, exists: {bop_data_dir.exists()}")
    print(f"NOCS data dir: {nocs_data_dir}, exists: {nocs_data_dir.exists()}")
    print(f"BOP root: {bop_dataset_root}, exists: {bop_dataset_root.exists()}")
    print(f"NOCS root: {nocs_dataset_root}, exists: {nocs_dataset_root.exists()}")
    
    # Read BOP data
    bop_train = []
    with open(bop_data_dir / "train.jsonl") as f:
        for line in f:
            bop_train.append(json.loads(line))
    
    bop_val = []
    with open(bop_data_dir / "val.jsonl") as f:
        for line in f:
            bop_val.append(json.loads(line))
    
    # Read NOCS data
    nocs_train = []
    with open(nocs_data_dir / "train.jsonl") as f:
        for line in f:
            nocs_train.append(json.loads(line))
    
    nocs_val = []
    with open(nocs_data_dir / "val.jsonl") as f:
        for line in f:
            nocs_val.append(json.loads(line))
    
    print(f"\n=== Data Summary ===")
    print(f"BOP train: {len(bop_train)}, val: {len(bop_val)}")
    print(f"NOCS train: {len(nocs_train)}, val: {len(nocs_val)}")
    
    # Merge training and validation sets
    # Assign new sequential IDs
    merged_train = []
    merged_val = []
    
    current_id = 0
    
    # Add BOP data
    for sample in bop_train:
        sample["id"] = current_id
        sample["sample_id"] = current_id
        merged_train.append(sample)
        current_id += 1
    
    for sample in bop_val:
        sample["id"] = current_id
        sample["sample_id"] = current_id
        merged_val.append(sample)
        current_id += 1
    
    # Add NOCS data
    for sample in nocs_train:
        sample["id"] = current_id
        sample["sample_id"] = current_id
        merged_train.append(sample)
        current_id += 1
    
    for sample in nocs_val:
        sample["id"] = current_id
        sample["sample_id"] = current_id
        merged_val.append(sample)
        current_id += 1
    
    # Write merged data
    with open(output_dir / "train.jsonl", "w") as f:
        for sample in merged_train:
            f.write(json.dumps(sample) + "\n")
    
    with open(output_dir / "val.jsonl", "w") as f:
        for sample in merged_val:
            f.write(json.dumps(sample) + "\n")
    
    print(f"\n=== Merged Data Summary ===")
    print(f"Combined train: {len(merged_train)}")
    print(f"Combined val: {len(merged_val)}")
    
    # Create or symlink images directory
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)
    
    # Copy object vocabulary
    vocab_src = bop_data_dir / "object_vocab.json"
    if vocab_src.exists():
        shutil.copy(vocab_src, output_dir / "object_vocab.json")
        print(f"Copied object vocabulary")
    
    # Write dataset statistics
    stats = {
        "total_train": len(merged_train),
        "total_val": len(merged_val),
        "bop_train": len(bop_train),
        "bop_val": len(bop_val),
        "nocs_train": len(nocs_train),
        "nocs_val": len(nocs_val),
        "datasets": ["lmo", "ycbv", "nocs_real275"],
        "description": "Combined BOP (LMO + YCBv) and NOCS Real275 dataset for robust spatial prediction"
    }
    with open(output_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nCombined dataset prepared in: {output_dir}")
    print(f"Next: Update training script to use these files and link images appropriately")

if __name__ == "__main__":
    output_dir = Path("qwen3_vl_spatial/data_nocs_included")
    merge_datasets(output_dir)
