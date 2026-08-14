from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime
from typing import Any

from app.config import get_settings
from app.pipeline import paddle_fallback, postprocess, preprocess, vlm_ocr
from app.pipeline.demo_ocr import DemoOCR
from app.schemas import Fields, Measurement, OCRRequest, OCRResponse
from app.workers.queue import BatchAggregator

logger = logging.getLogger(__name__)


class OCRPipeline:
    """Orkestrasi end-to-end: preprocess -> OCR (VLM/demo) -> fallback -> postprocess."""

    def __init__(self) -> None:
        s = get_settings()
        self.fallback_enabled = s.fallback_enabled
        self.exif_priority = s.exif_priority
        self.confidence_threshold = s.confidence_threshold
        self.demo_mode = s.demo_mode
        self.vlm: vlm_ocr.VLMClient | None = None
        self.demo: DemoOCR | None = None
        self.batch = BatchAggregator()
        self._init_stage()

    def _init_stage(self) -> None:
        if self.demo_mode:
            self.demo = DemoOCR()
            logger.info("OCRPipeline menggunakan DEMO MODE (PaddleOCR local)")
        else:
            self.vlm = vlm_ocr.VLMClient()
            s = get_settings()
            logger.info("OCRPipeline menggunakan VLM", vllm_url=s.vllm_base_url, model=s.vlm_model_path)

    async def run(self, request: OCRRequest) -> OCRResponse:
        t0 = time.perf_counter()
        rid = str(uuid.uuid4())

        img = preprocess.fetch_image(request.image_url, request.image_base64)
        cleaned_img, meta = preprocess.preprocess(img)
        image_b64 = preprocess.image_to_base64_jpeg(cleaned_img)

        if self.demo_mode and self.demo is not None:
            raw, model_confidence = self.demo.extract(cleaned_img, request.equipment_hint)
        elif self.vlm is not None:
            raw, model_confidence = await self.vlm.extract(image_b64, request.equipment_hint)
        else:
            raw, model_confidence = {}, 0.0

        pengukuran = raw.get("pengukuran") or {}
        pengukuran = pengukuran if isinstance(pengukuran, dict) else {"raw": pengukuran}

        warnings: list[str] = []

        if self.fallback_enabled and pengukuran:
            try:
                segs = paddle_fallback.recognize(cleaned_img)
                pengukuran, w = paddle_fallback.cross_check_measurement(pengukuran, segs)
                warnings.extend(w)
            except Exception:
                logger.warning("PaddleOCR fallback gagal jalankan", exc_info=True)
                warnings.append("fallback_ocr_failed")

        normalized, ppc_warnings = postprocess.normalize_fields(
            raw,
            exif_timestamp=meta.get("exif_timestamp"),
            exif_priority=self.exif_priority,
        )
        warnings.extend(ppc_warnings)

        normalized["pengukuran"] = pengukuran
        confidence = postprocess.estimate_confidence(normalized, warnings, model_confidence)

        fields = Fields(
            jenis=normalized.get("jenis"),
            jalur=normalized.get("jalur"),
            area=normalized.get("area"),
            lokasi=normalized.get("lokasi"),
            keterangan=normalized.get("keterangan"),
            pengukuran=Measurement(raw=normalized.get("pengukuran") or {}),
            tanggal_jam=_parse_dt(normalized.get("tanggal_jam")),
        )

        needs_review = confidence < self.confidence_threshold
        if needs_review:
            warnings.append(f"confidence_below_threshold:{confidence}")

        elapsed = int((time.perf_counter() - t0) * 1000)
        return OCRResponse(
            request_id=rid,
            confidence=confidence,
            fields=fields,
            warnings=warnings,
            needs_human_review=needs_review,
            elapsed_ms=elapsed,
        )

    async def run_batch(self, images: list[OCRRequest], equipment_hint: str | None = None) -> list[OCRResponse]:
        if equipment_hint:
            for img in images:
                img.equipment_hint = img.equipment_hint or equipment_hint
        results = await self.batch.process_batch(images, self.run)
        return [r for r in results if isinstance(r, OCRResponse)]

    async def close(self) -> None:
        if self.vlm is not None:
            await self.vlm.close()


def _parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None