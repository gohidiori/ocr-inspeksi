from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Anda adalah asisten OCR presisi tinggi untuk foto inspeksi conveyor dan main mining equipment
di perusahaan batubara. Baca seluruh isi foto dan kembalikan HANYA JSON valid (tanpa markdown code fence)
dengan field berikut:
{
  "jenis": "tipe inspeksi / equipment (string atau null)",
  "jalur": "kode jalur conveyor, mis. JL-03 (string atau null)",
  "area": "nama area kerja, mis. Crusher B (string atau null)",
  "lokasi": "koordinat / titik lokasi detail (string atau null)",
  "keterangan": "catatan inspeksi yang diketik di foto (string atau null)",
  "pengukuran": {"key_tanpa_spasi": "angka_dengan_satuan"} (object, kosong {} jika tidak ada),
  "tanggal_jam": "ISO 8601 dengan timezone Asia/Jakarta (string atau null jika tidak terbaca)"
}
Aturan ketat:
- JANGAN halusinasi field. Jika tidak ada di foto, isi null (string) atau {} (object).
- PENGUKURAN harus dipisahkan key-value dan sertakan satuan aslinya.
- tanggal_jam harus format YYYY-MM-DDTHH:MM:SS+07:00 jika terbaca.
- Output hanya JSON, tidak ada teks lain."""


class VLMClient:
    """Client ke vLLM OpenAI-compatible endpoint untuk Qwen2.5-VL."""

    def __init__(self) -> None:
        s = get_settings()
        self.base_url = s.vllm_base_url
        self.model = s.vlm_model_path
        self.api_key = s.vlm_api_key
        self.max_tokens = s.vlm_max_tokens
        self.temperature = s.vlm_temperature
        self.timeout = s.vlm_timeout
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )

    async def extract(self, image_b64: str, equipment_hint: str | None = None) -> tuple[dict[str, Any], float]:
        user_text = "Ekstrak data dari foto inspeksi ini."
        if equipment_hint:
            user_text += f" Equipment hint: {equipment_hint}."

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "logprobs": True,
            "top_logprobs": 1,
        }

        resp = await self._http.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        model_conf = _extract_logprob_confidence(choice)
        return _parse_json(content), model_conf

    async def close(self) -> None:
        await self._http.aclose()


def _extract_logprob_confidence(choice: dict[str, Any]) -> float:
    logprobs = choice.get("logprobs")
    if not logprobs or not logprobs.get("content"):
        return 0.7
    token_logprobs = [
        t.get("logprob", 0.0)
        for t in logprobs["content"]
        if t.get("logprob") is not None
    ]
    if not token_logprobs:
        return 0.7
    mean_lp = sum(token_logprobs) / len(token_logprobs)
    conf = math.exp(mean_lp)
    return round(max(0.0, min(1.0, conf)), 3)


def _clean_json_fence(content: str) -> str:
    content = content.strip()
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
    if match:
        return match.group(1).strip()
    if content.startswith("```"):
        content = content[3:]
    if content.endswith("```"):
        content = content[:-3]
    return content.strip()


def _parse_json(content: str) -> dict[str, Any]:
    content = _clean_json_fence(content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        logger.error("Gagal parse output VLM", content_preview=content[:500])
        return {
            "jenis": None,
            "jalur": None,
            "area": None,
            "lokasi": None,
            "keterangan": None,
            "pengukuran": {},
            "tanggal_jam": None,
        }