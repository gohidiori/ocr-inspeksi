from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from app.pipeline import preprocess


def _make_img_bytes(color=(255, 255, 255)) -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_image_to_base64_jpeg_round_trip():
    img = Image.new("RGB", (32, 32), (200, 100, 50))
    b64 = preprocess.image_to_base64_jpeg(img, quality=80)
    raw = base64.b64decode(b64)
    out = Image.open(io.BytesIO(raw))
    assert out.size == (32, 32)


def test_fetch_image_from_base64():
    b64 = base64.b64encode(_make_img_bytes()).decode()
    img = preprocess.fetch_image(None, b64)
    assert img.size == (64, 64)


def test_fetch_image_raises_without_anything():
    with pytest.raises(ValueError):
        preprocess.fetch_image(None, None)


def test_preprocess_returns_image_and_meta():
    img = Image.new("RGB", (128, 64), (220, 220, 220))
    out, meta = preprocess.preprocess(img)
    assert isinstance(out, Image.Image)
    assert isinstance(meta, dict)


def test_get_exif_timestamp_none_when_missing():
    img = Image.new("RGB", (16, 16))
    assert preprocess.get_exif_timestamp(img) is None