from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

_MASTER_JALUR: dict[str, str] = {}
_MASTER_AREA: dict[str, str] = {}


def _normalize(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def spell_correct(value: str | None, mapping: dict[str, str]) -> str | None:
    if value is None or not mapping:
        return value
    n = _normalize(value)
    if n in mapping:
        return mapping[n]
    nearest = next((k for k in mapping if n.startswith(k) or k.startswith(n)), None)
    if nearest:
        return mapping[nearest]
    return value


def _parse_datetime(s: Any) -> datetime | None:
    if s is None:
        return None
    if isinstance(s, datetime):
        return s
    text = str(s).strip()
    fmts = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S+07:00",
        "%d/%m/%Y %H:%M",
        "%d-%m-%Y %H:%M:%S",
    ]
    for f in fmts:
        try:
            return datetime.strptime(text, f)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def estimate_confidence(
    raw: dict[str, Any],
    warnings: list[str],
    model_confidence: float | None = None,
) -> float:
    total = 7
    filled = sum(1 for k in ("jenis", "jalur", "area", "lokasi", "keterangan", "tanggal_jam") if raw.get(k))
    pengukuran_filled = 1 if raw.get("pengukuran") else 0
    heuristic = (filled + pengukuran_filled) / total
    penalty = min(0.3, 0.05 * len(warnings))

    if model_confidence is not None:
        combined = 0.7 * model_confidence + 0.3 * heuristic
    else:
        combined = heuristic
    return round(max(0.0, min(1.0, combined - penalty)), 3)


def normalize_fields(
    raw: dict[str, Any],
    exif_timestamp: datetime | None = None,
    exif_priority: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    out: dict[str, Any] = {**raw}

    out["jalur"] = spell_correct(out.get("jalur"), _MASTER_JALUR)
    out["area"] = spell_correct(out.get("area"), _MASTER_AREA)

    dt = _parse_datetime(out.get("tanggal_jam"))
    if dt is None and exif_timestamp is not None and exif_priority:
        warnings.append("tanggal_jam: pakai EXIF (OCR gagal format)")
        dt = exif_timestamp
    out["tanggal_jam"] = dt.isoformat() if dt else None

    return out, warnings