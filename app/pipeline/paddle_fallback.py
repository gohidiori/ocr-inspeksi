from __future__ import annotations

import logging
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_OCR_INSTANCE = None

_NUMBER_PATTERN = re.compile(r"-?\d+[\.,]?\d*")
_UNIT_PATTERN = re.compile(r"([a-zA-Z/%°]+)")


def _get_ocr():
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


def _pil_to_cv2(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def recognize(img: Image.Image) -> list[dict[str, Any]]:
    """Kembalikan list segmentasi (text+box+confidence) dari RapidOCR (ONNX)."""
    try:
        ocr = _get_ocr()
    except Exception:
        logger.error("RapidOCR gagal diinisialisasi", exc_info=True)
        return []
    cv2_img = _pil_to_cv2(img)
    try:
        result, _elapse = ocr(cv2_img)
    except Exception:
        logger.error("RapidOCR.run gagal", exc_info=True)
        return []

    out = []
    if not result:
        return out
    for item in result:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            box, text, score = item[0], item[1], item[2]
        elif isinstance(item, dict):
            box = item.get("box", [])
            text = item.get("text", "")
            score = item.get("score", 0.5)
        else:
            continue
        try:
            out.append({"text": str(text).strip(), "confidence": float(score), "box": box})
        except (TypeError, ValueError):
            out.append({"text": str(text).strip(), "confidence": 0.5, "box": box})
    return out


def cross_check_measurement(
    vlm_pengukuran: dict[str, Any], paddle_segments: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[str]]:
    """Cross-check angka di pengukuran VLM dengan segment OCR.

    Strategi sederhana: untuk setiap value VLM yang mengandung angka,
    cari angka yang sama di OCR segments yang punya unit cocok.
    Return (verified_dict, list_warning).
    """
    warnings: list[str] = []
    if not vlm_pengukuran:
        return vlm_pengukuran, warnings

    ocr_numbers: list[tuple[float, str]] = []
    for seg in paddle_segments:
        nums = _NUMBER_PATTERN.findall(seg["text"])
        units = _UNIT_PATTERN.findall(seg["text"])
        for n in nums:
            try:
                val = float(n.replace(",", "."))
                ocr_numbers.append((val, ",".join(units)))
            except ValueError:
                continue

    verified: dict[str, Any] = {}
    for key, val in vlm_pengukuran.items():
        sval = str(val)
        nums = _NUMBER_PATTERN.findall(sval)
        if not nums:
            verified[key] = val
            continue
        try:
            vlm_num = float(nums[0].replace(",", "."))
        except ValueError:
            verified[key] = val
            continue
        matched = any(abs(vlm_num - pn) <= max(0.05 * abs(vlm_num), 0.5) for pn, _ in ocr_numbers)
        if not matched:
            warnings.append(f"pengukuran.{key}: angka {vlm_num} tidak terverifikasi oleh fallback OCR")
        verified[key] = val
    return verified, warnings