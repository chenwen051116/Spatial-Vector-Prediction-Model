#!/usr/bin/env python3
"""Train Qwen3-VL with combined BOP+NOCS data using Unsloth."""

from __future__ import annotations

# Allow loading truncated/partial image files without crashing
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import argparse
import inspect
import json
from pathlib import Path
from typing import Any


def str2bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "t", "yes", "y"}:
        return True
    if lowered in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finetune Qwen3-VL (Unsloth) on combined BOP+NOCS spatial data."
    )
    parser.add_argument(
        "--prepared-data-dir",
        type=Path,
        default=Path("qwen3_vl_spatial/data_nocs_included"),
        help="Directory containing combined train.jsonl / val.jsonl",
    )
    parser.add_argument(
        "--bop-dataset-root",
        type=Path,
        default=Path("output_bop_valid_3000plus"),
        help="Root folder for BOP images.",
    )
    parser.add_argument(
        "--nocs-dataset-root",
        type=Path,
        default=Path("data_nocs_real275_2500"),
        help="Root folder for NOCS images.",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=None,
        help="Optional explicit train JSONL path.",
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=None,
        help="Optional explicit val JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("qwen3_vl_spatial/runs/qwen3_vl_spatial_nocs_v2"),
        help="Training output directory.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        help="Base model ID or local path.",
    )
    parser.add_argument(
        "--load-in-4bit",
        type=str2bool,
        default=True,
        help="Use 4-bit loading.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=1024,
        help="Sequence length for SFT.",
    )
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=1,
        help="Per-device train batch size.",
    )
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=1,
        help="Per-device eval batch size.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=16,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=20,
        help="Warmup steps.",
    )
    parser.add_argument(
        "--num-train-epochs",
        type=float,
        default=2.0,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Override epochs with fixed steps.",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=100,
        help="Evaluate every N steps.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=100,
        help="Checkpoint save frequency.",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=3,
        help="How many checkpoints to keep.",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=10,
        help="Logging frequency.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.001,
        help="Weight decay.",
    )
    parser.add_argument(
        "--lr-scheduler-type",
        type=str,
        default="linear",
        help="Scheduler type.",
    )
    parser.add_argument(
        "--optim",
        type=str,
        default="adamw_8bit",
        help="Optimizer.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Random seed.",
    )
    parser.add_argument(
        "--report-to",
        type=str,
        default="none",
        help="Reporting backend.",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=16,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA alpha.",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.0,
        help="LoRA dropout.",
    )
    parser.add_argument(
        "--finetune-vision-layers",
        type=str2bool,
        default=True,
        help="Finetune vision layers.",
    )
    parser.add_argument(
        "--finetune-language-layers",
        type=str2bool,
        default=True,
        help="Finetune language layers.",
    )
    parser.add_argument(
        "--finetune-attention-modules",
        type=str2bool,
        default=True,
        help="Finetune attention modules.",
    )
    parser.add_argument(
        "--finetune-mlp-modules",
        type=str2bool,
        default=True,
        help="Finetune MLP modules.",
    )
    parser.add_argument(
        "--limit-train-samples",
        type=int,
        default=0,
        help="Optional cap on train samples.",
    )
    parser.add_argument(
        "--limit-val-samples",
        type=int,
        default=0,
        help="Optional cap on val samples.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_index, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_index}: invalid JSON: {error}") from error
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_index}: row is not a JSON object")
            rows.append(obj)
    return rows


def resolve_split_path(prepared_data_dir: Path, explicit_path: Path | None, split_name: str) -> Path:
    if explicit_path is not None:
        return explicit_path
    return prepared_data_dir / f"{split_name}.jsonl"


def resolve_image_path(
    row: dict[str, Any],
    bop_root: Path,
    nocs_root: Path,
) -> Path:
    """Resolve image path, trying multiple roots to support diverse dataset sources."""
    dataset_name = row.get("dataset_name", "")
    image_rel_path = row["image_rel_path"]

    candidates = []
    if "nocs" in dataset_name.lower():
        candidates.append(nocs_root / image_rel_path)
    candidates.append(bop_root / image_rel_path)
    # Fallback: converted_datasets/<dataset_name>/<rel_path>
    project_root = bop_root.parent
    if dataset_name:
        candidates.append(project_root / "converted_datasets" / dataset_name / image_rel_path)
    # Also try ood directories for housecat/hope/nocs eval data
    for ood_dir in project_root.glob("ood_*"):
        if ood_dir.is_dir():
            candidates.append(ood_dir / image_rel_path)

    for p in candidates:
        if p.resolve().exists():
            return p.resolve()

    # Return the default (will trigger "missing_images" handling in caller)
    if "nocs" in dataset_name.lower():
        return (nocs_root / image_rel_path).resolve()
    return (bop_root / image_rel_path).resolve()


def build_hf_dataset(
    *,
    rows: list[dict[str, Any]],
    bop_root: Path,
    nocs_root: Path,
    split_name: str,
    limit_samples: int = 0,
) -> Any:
    from datasets import Dataset, Image

    if limit_samples > 0:
        rows = rows[:limit_samples]

    records: list[dict[str, Any]] = []
    missing_images = []
    
    for row in rows:
        image_path = resolve_image_path(row, bop_root, nocs_root)
        
        if not image_path.exists():
            missing_images.append((row.get("id"), str(image_path)))
            continue
        
        records.append(
            {
                "id": int(row["id"]),
                "dataset_name": str(row["dataset_name"]),
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "image": str(image_path),
            }
        )

    if missing_images:
        print(f"Warning: {len(missing_images)} images not found in {split_name} split")
        for idx, path in missing_images[:5]:
            print(f"  Example: id={idx}, path={path}")

    if not records:
        raise RuntimeError(f"{split_name} split has no valid records")

    dataset = Dataset.from_list(records)
    dataset = dataset.cast_column("image", Image())

    def to_messages(sample: dict[str, Any]) -> dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": sample["question"]},
                    {"type": "image", "image": sample["image"]},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": sample["answer"]},
                ],
            },
        ]
        return {"messages": messages}

    dataset = dataset.map(to_messages, desc=f"{split_name}: convert to messages")
    dataset = dataset.select_columns(["messages"])
    return dataset


def training_precision_kwargs() -> dict[str, bool]:
    import torch

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    fp16 = not bf16
    return {"bf16": bf16, "fp16": fp16}


def make_sft_config_kwargs(args: argparse.Namespace, has_eval: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "warmup_steps": args.warmup_steps,
        "learning_rate": args.learning_rate,
        "logging_steps": args.logging_steps,
        "optim": args.optim,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": args.lr_scheduler_type,
        "seed": args.seed,
        "output_dir": str(args.output_dir),
        "report_to": args.report_to,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "remove_unused_columns": False,
        "dataset_text_field": "",
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "max_length": args.max_length,
    }
    kwargs.update(training_precision_kwargs())

    if args.max_steps > 0:
        kwargs["max_steps"] = args.max_steps
    else:
        kwargs["max_steps"] = -1
        kwargs["num_train_epochs"] = args.num_train_epochs

    if has_eval and args.eval_steps > 0:
        from trl import SFTConfig

        signature = inspect.signature(SFTConfig.__init__)
        parameter_names = set(signature.parameters.keys())
        if "eval_strategy" in parameter_names:
            kwargs["eval_strategy"] = "steps"
        elif "evaluation_strategy" in parameter_names:
            kwargs["evaluation_strategy"] = "steps"
        kwargs["eval_steps"] = args.eval_steps

    return kwargs


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_path = resolve_split_path(args.prepared_data_dir, args.train_jsonl, "train")
    val_path = resolve_split_path(args.prepared_data_dir, args.val_jsonl, "val")

    if not train_path.exists():
        raise FileNotFoundError(f"Train split not found: {train_path}")
    train_rows = read_jsonl(train_path)
    if not train_rows:
        raise RuntimeError(f"Train split is empty: {train_path}")

    val_rows: list[dict[str, Any]] = []
    if val_path.exists():
        val_rows = read_jsonl(val_path)

    print(f"BOP root: {args.bop_dataset_root}")
    print(f"NOCS root: {args.nocs_dataset_root}")
    print(f"Train samples: {len(train_rows)}")
    print(f"Val samples: {len(val_rows)}")

    train_dataset = build_hf_dataset(
        rows=train_rows,
        bop_root=args.bop_dataset_root,
        nocs_root=args.nocs_dataset_root,
        split_name="train",
        limit_samples=args.limit_train_samples,
    )
    eval_dataset = None
    if val_rows:
        eval_dataset = build_hf_dataset(
            rows=val_rows,
            bop_root=args.bop_dataset_root,
            nocs_root=args.nocs_dataset_root,
            split_name="val",
            limit_samples=args.limit_val_samples,
        )

    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.model_name,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing="unsloth",
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=args.finetune_vision_layers,
        finetune_language_layers=args.finetune_language_layers,
        finetune_attention_modules=args.finetune_attention_modules,
        finetune_mlp_modules=args.finetune_mlp_modules,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )

    FastVisionModel.for_training(model)

    sft_kwargs = make_sft_config_kwargs(args, has_eval=eval_dataset is not None)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=SFTConfig(**sft_kwargs),
    )

    train_result = trainer.train()

    adapter_dir = args.output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics_path = args.output_dir / "train_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(train_result.metrics, handle, indent=2)

    run_config_path = args.output_dir / "run_config.json"
    with run_config_path.open("w", encoding="utf-8") as handle:
        serializable_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        json.dump(serializable_args, handle, indent=2)

    print("=== Training Completed ===")
    print(f"Train samples:  {len(train_dataset)}")
    print(f"Eval samples:   {0 if eval_dataset is None else len(eval_dataset)}")
    print(f"Output dir:     {args.output_dir}")
    print(f"Adapter saved:  {adapter_dir}")
    print(f"Metrics path:   {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
