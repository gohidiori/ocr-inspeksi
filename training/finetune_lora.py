"""Fine-tune Qwen2.5-VL-7B-Instruct dengan LoRA (PEFT) untuk OCR inspeksi.

Usage:
    python training/finetune_lora.py \
        --data data/train.jsonl \
        --base Qwen/Qwen2.5-VL-7B-Instruct \
        --output checkpoints/qwen25vl-ocr-lora \
        --epochs 3 --lr 2e-4 --rank 32 --batch 2 --grad-accum 8

Catatan: butuh GPU 24GB+ (1-2 GPU). Untuk 80GB+ bisa tingkatkan batch & rank.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="JSONL SFT dataset")
    parser.add_argument("--base", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VLMClass
    except ImportError:
        from transformers import AutoModelForVision2Seq as VLMClass
    from trl import SFTTrainer, SFTConfig

    print(f"[+] Loading processor & model: {args.base}")
    processor = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)

    model = VLMClass.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager",
        trust_remote_code=True,
    )

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    print(f"[+] Loading dataset from {args.data}")
    raw_lines = [
        line for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    records = [json.loads(line) for line in raw_lines]

    def _format(example: dict) -> dict:
        messages = example["messages"]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text, "image_path": example.get("image_path") or ""}

    ds = Dataset.from_list(records).map(_format)

    cfg = SFTConfig(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        max_length=args.max_len,
        gradient_checkpointing=True,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(str(args.output))
    processor.save_pretrained(str(args.output))
    print(f"[+] LoRA saved -> {args.output}")


if __name__ == "__main__":
    main()