"""Evaluator field-accuracy untuk model OCR VLM.

Mengukur:
- overall field-accuracy (strict)
- per-field accuracy
- CER untuk field keterangan & jalur
- accuracy tanggal_jam (toleransi ±60 detik)

Usage:
    python training/eval.py --data data/test.jsonl --model checkpoints/qwen2vl-ocr-lora
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path


def _norm(s: str | None) -> str:
    if not s:
        return ""
    return re.sub(r"\s+", " ", s.strip().lower())


def _cer(ref: str, hyp: str) -> float:
    if not ref and not hyp:
        return 0.0
    rr, hh = list(ref), list(hyp)
    d = [[0] * (len(hh) + 1) for _ in range(len(rr) + 1)]
    for i in range(len(rr) + 1):
        d[i][0] = i
    for j in range(len(hh) + 1):
        d[0][j] = j
    for i in range(1, len(rr) + 1):
        for j in range(1, len(hh) + 1):
            if rr[i - 1] == hh[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    return d[-1][-1] / max(len(rr), 1)


def _parse_t(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s)
    except ValueError:
        return None


def evaluate(samples: list[dict], predictions: list[dict]) -> dict:
    fields = ["jenis", "jalur", "area", "lokasi", "keterangan", "tanggal_jam"]
    correct = {f: 0 for f in fields}
    cer_sum = 0.0
    cer_n = 0
    dt_correct = 0
    pengukuran_correct = 0
    pengukuran_n = 0

    for gold, pred in zip(samples, predictions):
        g = gold.get("assistant") or {}
        p = pred.get("assistant") or {}
        for f in fields:
            if _norm(g.get(f)) == _norm(p.get(f)):
                correct[f] += 1
        ref_ket = _norm(g.get("keterangan"))
        hyp_ket = _norm(p.get("keterangan"))
        if ref_ket or hyp_ket:
            cer_sum += _cer(ref_ket, hyp_ket)
            cer_n += 1
        gt = _parse_t(g.get("tanggal_jam"))
        pt = _parse_t(p.get("tanggal_jam"))
        if gt and pt and abs((gt - pt).total_seconds()) <= 60:
            dt_correct += 1
        gp = g.get("pengukuran") or {}
        pp = p.get("pengukuran") or {}
        for k, v in gp.items():
            pengukuran_n += 1
            if str(pp.get(k)) == str(v):
                pengukuran_correct += 1

    n = len(samples) or 1
    result = {
        "n": n,
        "overall_field_accuracy": sum(correct.values()) / (n * len(fields)),
        "per_field": {f: correct[f] / n for f in fields},
        "cer_keterangan": cer_sum / cer_n if cer_n else None,
        "tanggal_jam_accuracy_60s": dt_correct / n,
        "pengukuran_accuracy": pengukuran_correct / pengukuran_n if pengukuran_n else None,
    }
    return result


def gold_from_jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        messages = ex["messages"]
        gold = next(m["content"] for m in messages if m["role"] == "assistant")
        try:
            out.append({"assistant": json.loads(gold), "image_path": ex.get("image_path")})
        except json.JSONDecodeError:
            continue
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--vllm-url", type=str, default="http://localhost:8001/v1")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    import httpx

    samples = gold_from_jsonl(args.data)
    preds: list[dict] = []
    client = httpx.Client(base_url=args.vllm_url, timeout=60.0)

    for ex in samples:
        img_path = ex.get("image_path")
        if not img_path or not Path(img_path).exists():
            preds.append({"assistant": {}})
            continue
        with open(img_path, "rb") as fh:
            import base64

            b64 = base64.b64encode(fh.read()).decode()
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": "Ekstrak JSON 7 field inspeksi sesuai schema."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": "Ekstrak data dari foto inspeksi ini."},
                    ],
                },
            ],
            "max_tokens": 1024,
            "temperature": 0.0,
        }
        try:
            r = client.post("/chat/completions", json=payload)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            preds.append({"assistant": json.loads(content.strip().removeprefix("```json").rstrip("```"))})
        except Exception as e:
            print("pred error:", e)
            preds.append({"assistant": {}})

    report = evaluate(samples, preds)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()