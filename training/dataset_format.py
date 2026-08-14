"""Konversi ekspor Label Studio JSON menjadi dataset SFT untuk Qwen2-VL.

Format output (JSONL) tiap baris:
{
  "image_path": "abs/path.jpg",
  "messages": [
    {"role": "system", "content": "<system prompt>"},
    {"role": "user", "content": "Ekstrak data dari foto inspeksi ini."},
    {"role": "assistant", "content": "{\"jenis\":..., ..." }
  ]
}

Cara pakai:
    python training/dataset_format.py --input label-studio-export.json --out data/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _build_assistant(boxed_fields: dict[str, str | None]) -> str:
    """Bungkus field jadi JSON dengan urutan konsisten."""
    payload = {
        "jenis": boxed_fields.get("jenis"),
        "jalur": boxed_fields.get("jalur"),
        "area": boxed_fields.get("area"),
        "lokasi": boxed_fields.get("lokasi"),
        "keterangan": boxed_fields.get("keterangan"),
        "pengukuran": boxed_fields.get("pengukuran") or {},
        "tanggal_jam": boxed_fields.get("tanggal_jam"),
    }
    return json.dumps(payload, ensure_ascii=False)


def convert(input_path: Path, output_path: Path, image_root: Path | None = None) -> int:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for item in data:
            annotations = item.get("annotations") or []
            if not annotations:
                continue
            result = annotations[0].get("result", [])

            image_path = item.get("data", {}).get("image", "")
            if image_path and image_root:
                image_path = str(Path(image_root) / os.path.basename(image_path))

            fields: dict[str, str] = {}
            current_label: str | None = None
            for r in result:
                if r.get("type") == "rectanglelabels":
                    label = (r.get("value") or {}).get("rectanglelabels", [None])[0]
                    current_label = label
                elif r.get("type") == "textarea":
                    text_value = r.get("value", {}).get("text", [])
                    if isinstance(text_value, list) and text_value:
                        text_value = text_value[0]
                    if current_label:
                        fields[current_label] = text_value
                        current_label = None

            line = {
                "image_path": image_path,
                "messages": [
                    {"role": "system", "content": "Ekstrak JSON 7 field inspeksi sesuai schema."},
                    {"role": "user", "content": "Ekstrak data dari foto inspeksi ini."},
                    {"role": "assistant", "content": _build_assistant(fields)},
                ],
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    p = argparse.ArgumentParser(description="Konversi Label Studio export -> SFT JSONL")
    p.add_argument("--input", type=Path, required=True, help="Path file export Label Studio JSON")
    p.add_argument("--out", type=Path, required=True, help="Path file output JSONL")
    p.add_argument("--image-root", type=Path, default=None, help="Root folder folder image lokal")
    args = p.parse_args()
    n = convert(args.input, args.out, args.image_root)
    print(f"OK: {n} samples -> {args.out}")


if __name__ == "__main__":
    main()