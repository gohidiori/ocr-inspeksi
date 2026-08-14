from __future__ import annotations

import base64
import io
import logging
from datetime import datetime
from typing import Any, BinaryIO

import cv2
import httpx
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def _pil_to_cv2(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _cv2_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _enhance_contrast(cv2_img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    merged_lab = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def resize_if_large(cv2_img: np.ndarray, max_dim: int = 2048) -> tuple[np.ndarray, bool]:
    h, w = cv2_img.shape[:2]
    if max(h, w) <= max_dim:
        return cv2_img, False
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(cv2_img, (new_w, new_h), interpolation=cv2.INTER_AREA), True


def _deskew(img_gray: np.ndarray) -> np.ndarray:
    thresh = cv2.adaptiveThreshold(
        img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    coords = np.column_stack(np.where(thresh > 0))
    if coords.size == 0:
        return np.zeros((2, 3), dtype=np.float32)
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.5:
        return np.zeros((2, 3), dtype=np.float32)
    h, w = img_gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return M


def get_exif_timestamp(img: Image.Image) -> datetime | None:
    try:
        exif = img.getexif()
        for tag in (36867, 36868, 306):
            if tag in exif:
                return datetime.strptime(exif[tag], "%Y:%m:%d %H:%M:%S")
    except Exception:
        logger.debug("EXIF timestamp parsing failed", exc_info=True)
    return None


def fetch_image(image_url: str | None, image_base64: str | None) -> Image.Image:
    if image_base64:
        img_bytes = base64.b64decode(image_base64)
        return Image.open(io.BytesIO(img_bytes))
    if image_url is None:
        raise ValueError("Either image_url or image_base64 must be provided")
    with httpx.Client(timeout=30.0) as client:
        r = client.get(image_url)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content))


def preprocess(img: Image.Image) -> tuple[Image.Image, dict[str, Any]]:
    meta: dict[str, Any] = {}

    img = ImageOps.exif_transpose(img)
    exif_ts = get_exif_timestamp(img)
    if exif_ts:
        meta["exif_timestamp"] = exif_ts

    cv2_img = _pil_to_cv2(img)
    gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)

    M = _deskew(gray)
    if M.any():
        h, w = gray.shape
        cv2_img = cv2.warpAffine(cv2_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        meta["deskewed"] = True

    cv2_img = _enhance_contrast(cv2_img)
    cv2_img, was_resized = resize_if_large(cv2_img)
    if was_resized:
        meta["resized"] = True

    out = _cv2_to_pil(cv2_img)
    return out, meta


def image_to_base64_jpeg(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def read_image_bytes(file: BinaryIO) -> Image.Image:
    return Image.open(io.BytesIO(file.read()))