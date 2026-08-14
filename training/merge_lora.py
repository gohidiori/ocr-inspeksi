"""Merge LoRA adapter ke base model Qwen2.5-VL untuk deployment.

Usage:
    python training/merge_lora.py \
        --base Qwen/Qwen2.5-VL-7B-Instruct \
        --lora checkpoints/qwen25vl-ocr-lora-v1 \
        --out checkpoints/qwen25vl-ocr-merged-v1
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter ke base model")
    parser.add_argument("--base", type=str, required=True, help="Path/nama model base HuggingFace")
    parser.add_argument("--lora", type=Path, required=True, help="Path ke folder LoRA checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Path output merged model")
    parser.add_argument("--device", type=str, default="cpu", help="Device untuk load model (cpu/cuda)")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Dtype output (float16/bfloat16/float32)")
    args = parser.parse_args()

    import torch
    from peft import PeftModel

    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VLMClass
        from transformers import AutoProcessor
    except ImportError:
        from transformers import AutoModelForVision2Seq as VLMClass
        from transformers import AutoProcessor

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    use_dtype = dtype_map.get(args.dtype, torch.bfloat16)

    print(f"[+] Loading base model: {args.base}")
    model = VLMClass.from_pretrained(
        args.base,
        torch_dtype=use_dtype,
        trust_remote_code=True,
        device_map=args.device if args.device != "cpu" else None,
    )

    print(f"[+] Loading LoRA adapter: {args.lora}")
    model = PeftModel.from_pretrained(model, str(args.lora))

    print("[+] Merging LoRA into base weights...")
    merged = model.merge_and_unload()

    print(f"[+] Saving merged model to: {args.out}")
    merged.save_pretrained(str(args.out), safe_serialization=True)

    print("[+] Loading & saving processor...")
    processor = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)
    processor.save_pretrained(str(args.out))

    print(f"[+] Done! Merged model saved to {args.out}")


if __name__ == "__main__":
    main()