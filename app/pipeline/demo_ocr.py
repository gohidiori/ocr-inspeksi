from __future__ import annotations

import io
import logging
import os
import re
from datetime import datetime, timezone, timedelta

import cv2
import numpy as np
from PIL import Image

from app.config import get_settings

logger = logging.getLogger(__name__)

_LOCAL_TZ = timezone(timedelta(hours=7))

_NAMA_FIELD = ["jenis", "jalur", "area", "lokasi", "keterangan", "pengukuran", "tanggal_jam"]

class DemoOCR:
    """Demo OCR menggunakan RapidOCR (ONNX Runtime) + regex-based extraction.
    Bisa dijalankan tanpa GPU/vLLM — cukup CPU, cross-platform (Windows/Linux/Mac).
    """

    def __init__(self) -> None:
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
        return self._ocr

    def _recognize(self, img: Image.Image) -> list[dict]:
        cv2_img = np.array(img.convert("RGB"))
        cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_RGB2BGR)
        ocr = self._get_ocr()
        try:
            result, _elapse = ocr(cv2_img)
        except Exception:
            logger.warning("RapidOCR predict gagal", exc_info=True)
            return []
        if not result:
            return []
        out = []
        for item in result:
            # format: [box, text, score]
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                box, text, score = item[0], item[1], item[2]
            elif isinstance(item, dict):
                box = item.get("box", [])
                text = item.get("text", "")
                score = item.get("score", 0.5)
            else:
                continue
            try:
                out.append({"text": str(text).strip(), "confidence": float(score)})
            except (TypeError, ValueError):
                out.append({"text": str(text).strip(), "confidence": 0.5})
        return out

    def extract(self, img: Image.Image, equipment_hint: str | None = None) -> tuple[dict, float]:
        segments = self._recognize(img)
        if not segments:
            return {
                "jenis": None,
                "jalur": None,
                "area": None,
                "lokasi": None,
                "keterangan": "PaddleOCR engine not available. Set DEMO_MODE=false for VLM mode with GPU.",
                "pengukuran": {},
                "tanggal_jam": datetime.now(tz=_LOCAL_TZ).isoformat(),
            }, 0.0

        all_text = " ".join(s.get("text", "") for s in segments)

        jenis = _match_jenis(all_text, segments)
        jalur = _match_jalur(all_text, segments)
        area = _match_area(all_text, segments)
        lokasi = _match_lokasi(all_text, segments)
        keterangan = _match_keterangan(all_text, segments)
        pengukuran = _match_pengukuran(all_text, segments)
        tanggal_jam = _match_tanggal(all_text, segments)

        avg_conf = sum(s.get("confidence", 0.5) for s in segments) / max(len(segments), 1)
        model_confidence = round(min(0.85, avg_conf), 3)

        return {
            "jenis": jenis,
            "jalur": jalur,
            "area": area,
            "lokasi": lokasi,
            "keterangan": keterangan,
            "pengukuran": pengukuran,
            "tanggal_jam": tanggal_jam,
        }, model_confidence


# --- regex extraction helpers ---

def _match_jenis(full: str, segments: list[dict]) -> str | None:
    patterns = [
        r"(Inspeksi\s*(Harian|Rutin|Mingguan|Bulanan)?\s*(Conveyor|Equipment|Unit|Crusher|Belt)?[\w\s]*)",
        r"(Type\s*[:=]\s*.+?)(?:\s|$)",
        r"(Jenis\s*(Inspeksi|Check)?\s*[:=]?\s*.+?)(?:\s|$)",
    ]
    for p in patterns:
        m = re.search(p, full, re.IGNORECASE)
        if m:
            return m.group(1).strip().rstrip(".,;")
    for seg in segments:
        t = seg["text"].lower()
        if "jenis" in t or "inspeksi" in t or "inspection" in t:
            return seg["text"]
    return None


def _match_jalur(full: str, segments: list[dict]) -> str | None:
    m = re.search(r"JL\s*[-.:]?\s*\d+", full, re.IGNORECASE)
    if m:
        return re.sub(r"\s+", "", m.group(0).upper().replace("JL", "JL-").replace("JL--", "JL-"))
    m = re.search(r"(?:Jalur|Line)\s*[:=]?\s*(JL\s*[-.:]?\s*\d+)", full, re.IGNORECASE)
    if m:
        return re.sub(r"\s+", "", m.group(2).upper().replace("JL", "JL-").replace("JL--", "JL-"))
    for seg in segments:
        t = seg["text"].upper()
        m = re.match(r"^(JL\s*[-.:]?\s*\d+)", t)
        if m:
            return re.sub(r"\s+", "", m.group(1).upper().replace("JL", "JL-").replace("JL--", "JL-"))
    return None


def _match_area(full: str, segments: list[dict]) -> str | None:
    patterns = [
        r"(Area\s*[:=]?\s*.+?)(?:\s(?=Jalur|Line|Lokasi|Keterangan|Pengukuran|Tanggal|\d{1,2}[/-]\d{1,2})|$)",
        r"(?:Area\s+)?(Crusher\s*[A-C]?)",
        r"(?:Area\s+)?(Stockpile\s*[1-9]?)",
        r"(?:Area\s+)?(ROM\s*[1-9]?)",
        r"(?:Area\s+)?(Workshop\s*\w*)",
    ]
    for p in patterns:
        m = re.search(p, full, re.IGNORECASE)
        if m:
            return m.group(1).strip().rstrip(".,;")
    for seg in segments:
        if seg["text"].lower().startswith("area"):
            return seg["text"]
    return None


def _match_lokasi(full: str, segments: list[dict]) -> str | None:
    m = re.search(r"(?:Lokasi|Location)\s*[:=]?\s*(.+?)(?:\s(?=Keterangan|Pengukuran|Tanggal|\d{1,2}[/-]\d{1,2})|$)", full, re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".,;")
    m = re.search(r"BT\s*[-.:]?\s*\d+[\s]*Pillar\s*\d*", full, re.IGNORECASE)
    if m:
        return m.group(0).strip()
    m = re.search(r"(GP|MP|PIT)\s*[-.:]?\s*\d+", full, re.IGNORECASE)
    if m:
        return m.group(0).strip()
    for seg in segments:
        if seg["text"].lower().startswith("lokasi") or seg["text"].lower().startswith("location"):
            return seg["text"]
    return None


def _match_keterangan(full: str, segments: list[dict]) -> str | None:
    m = re.search(r"(?:Keterangan|Remarks?|Catatan|Note)\s*[:=]?\s*(.+?)(?:\s(?=Pengukuran|Tanggal|\d{1,2}[/-]\d{1,2})|$)", full, re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".,;")
    for seg in segments:
        t = seg["text"].lower()
        if "keterangan" in t or "remarks" in t or "catatan" in t or "note" in t:
            return seg["text"]
    longest = max((s["text"] for s in segments), key=len) if segments else None
    if longest and len(longest) > 20:
        return longest
    return None


def _match_pengukuran(full: str, segments: list[dict]) -> dict[str, str]:
    raw: dict[str, str] = {}
    num_unit_pattern = re.compile(r"(\d+[\.,]?\d*)\s*([a-zA-Z/%°]+)")
    for seg in segments:
        t = seg["text"]
        matches = num_unit_pattern.findall(t)
        for num, unit in matches:
            key = re.sub(r"[^a-zA-Z0-9_]", "_", unit.lower())[:20]
            raw[key] = f"{num}_{unit}"
    return raw


def _match_tanggal(full: str, segments: list[dict]) -> str | None:
    patterns = [
        r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?)",
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{4}\s+\d{1,2}:\d{2}(?::\d{2})?)",
    ]
    for p in patterns:
        m = re.search(p, full)
        if m:
            raw = m.group(0)
            for fmt in (
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d %H:%M",
                "%d/%m/%Y %H:%M:%S",
                "%d/%m/%Y %H:%M",
                "%d-%m-%Y %H:%M:%S",
                "%d-%m-%Y %H:%M",
            ):
                try:
                    dt = datetime.strptime(raw, fmt)
                    dt = dt.replace(tzinfo=_LOCAL_TZ)
                    return dt.isoformat()
                except ValueError:
                    continue
    for seg in segments:
        t = seg["text"]
        for fmt in (
            ("%Y-%m-%d %H:%M:%S", r"\d{4}[-/]\d{2}[-/]\d{2}\s+\d{2}:\d{2}"),
            ("%d/%m/%Y %H:%M", r"\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}"),
        ):
            if re.search(fmt[1], t):
                try:
                    dt = datetime.strptime(t, fmt[0])
                    return dt.replace(tzinfo=_LOCAL_TZ).isoformat()
                except ValueError:
                    pass
    return datetime.now(tz=_LOCAL_TZ).isoformat()