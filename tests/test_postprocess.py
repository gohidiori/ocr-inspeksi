from __future__ import annotations

from datetime import datetime

from app.pipeline import postprocess


def test_spell_correct_preserves_known_value():
    mapping = {"JL03": "JL-03"}
    assert postprocess.spell_correct("JL03", mapping) == "JL-03"
    assert postprocess.spell_correct("jl 3", mapping) == "jl 3"
    assert postprocess.spell_correct(None, mapping) is None


def test_spell_correct_passes_unknown():
    assert postprocess.spell_correct("XX99", {"JL03": "JL-03"}) == "XX99"


def test_parse_datetime_handles_iso():
    assert postprocess._parse_datetime("2026-08-06T14:32:00+07:00") == datetime.fromisoformat(
        "2026-08-06T14:32:00+07:00"
    )
    assert postprocess._parse_datetime("06/08/2026 14:32") is not None
    assert postprocess._parse_datetime(None) is None


def test_parse_datetime_invalid_returns_none():
    assert postprocess._parse_datetime("not-a-date") is None


def test_normalize_fields_uses_exif_when_ocr_missing():
    raw = {
        "jenis": "Inspeksi Conveyor",
        "jalur": "JL-03",
        "area": "Crusher B",
        "lokasi": "BT-12",
        "keterangan": "Belt ok",
        "pengukuran": {"temp_c": "47"},
        "tanggal_jam": None,
    }
    out, warnings = postprocess.normalize_fields(
        raw,
        exif_timestamp=datetime(2026, 8, 6, 14, 32, 0),
        exif_priority=True,
    )
    assert out["tanggal_jam"].startswith("2026-08-06T14:32:00")
    assert any("EXIF" in w for w in warnings)


def test_estimate_confidence_with_model():
    raw = {
        "jenis": "X", "jalur": "Y", "area": "Z", "lokasi": "L",
        "keterangan": "K", "tanggal_jam": "2026-08-06T14:32:00+07:00",
        "pengukuran": {"x": "1"},
    }
    conf = postprocess.estimate_confidence(raw, [], model_confidence=0.95)
    assert conf >= 0.93


def test_estimate_confidence_without_model():
    raw = {
        "jenis": "X", "jalur": "Y", "area": "Z", "lokasi": "L",
        "keterangan": "K", "tanggal_jam": "2026-08-06T14:32:00+07:00",
        "pengukuran": {"x": "1"},
    }
    conf = postprocess.estimate_confidence(raw, [])
    assert conf == 1.0


def test_estimate_confidence_penalises_warnings():
    raw = {
        "jenis": "X", "jalur": "Y", "area": "Z", "lokasi": "L",
        "keterangan": None, "tanggal_jam": None,
        "pengukuran": {},
    }
    conf = postprocess.estimate_confidence(raw, ["a", "b", "c", "c", "c", "c", "c"])
    assert conf < 1.0 and conf >= 0