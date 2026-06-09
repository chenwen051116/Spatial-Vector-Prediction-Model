#!/usr/bin/env python3
"""Run single-image inference with a finetuned Qwen3-VL spatial adapter."""

from __future__ import annotations

import argparse
from pathlib import Path


def str2bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "t", "yes", "y"}:
        return True
    if lowered in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inference helper for finetuned Qwen3-VL spatial model."
    )
    parser.add_argument("--model-path", type=Path, required=True, help="Adapter path.")
    parser.add_argument("--image-path", type=Path, required=True, help="Input RGB image.")
    parser.add_argument(
        "--question",
        type=str,
        default="What is the spatial vector from object_1 to object_2 in camera space? Return JSON.",
        help="Free-form user question.",
    )
    parser.add_argument(
        "--load-in-4bit",
        type=str2bool,
        default=True,
        help="Load in 4bit.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--do-sample", type=str2bool, default=False)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.image_path.exists():
        raise FileNotFoundError(f"Image not found: {args.image_path}")

    from unsloth import FastVisionModel
    from peft import PeftModel
    import torch
    from PIL import Image

    # Load base model to get the correct processor (tokenizer in vision context)
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=args.load_in_4bit,
    )
    
    # Load the trained LoRA adapter weights
    model = PeftModel.from_pretrained(
        model,
        str(args.model_path),
    )
    
    FastVisionModel.for_inference(model)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    image = Image.open(args.image_path).convert("RGB")
    question = args.question

    # For Qwen3-VL: create messages, apply chat template, then tokenize
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image", "image": image},
            ],
        }
    ]
    
    # Apply chat template to get formatted text, then tokenize with images
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    inputs = tokenizer(
        text=text,
        images=[image],
        return_tensors="pt",
    ).to(device)

    generate_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "use_cache": True,
        "do_sample": args.do_sample,
    }
    if args.do_sample:
        generate_kwargs["temperature"] = args.temperature
        generate_kwargs["top_p"] = args.top_p

    with torch.inference_mode():
        outputs = model.generate(**inputs, **generate_kwargs)
    input_tokens = int(inputs["input_ids"].shape[1])
    text = tokenizer.decode(outputs[0][input_tokens:], skip_special_tokens=True).strip()
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
