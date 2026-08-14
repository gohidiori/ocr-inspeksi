from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class OCRRequest(BaseModel):
    image_url: str | None = Field(default=None, description="URL gambar inspeksi")
    image_base64: str | None = Field(default=None, description="Gambar base64 (tanpa prefix data:...)")
    equipment_hint: str | None = Field(
        default=None,
        description="Hint jenis equipment: conveyor | crusher | hauler | dll. Bantu rule parser",
    )


class Measurement(BaseModel):
    raw: dict[str, Any] = Field(default_factory=dict, description="Pasangan key:value mentah dari model")

    def get(self, key: str) -> Any:
        return self.raw.get(key)


class Fields(BaseModel):
    jenis: str | None = None
    jalur: str | None = None
    area: str | None = None
    lokasi: str | None = None
    keterangan: str | None = None
    pengukuran: Measurement = Field(default_factory=Measurement)
    tanggal_jam: datetime | None = None


class OCRResponse(BaseModel):
    request_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    fields: Fields
    warnings: list[str] = Field(default_factory=list)
    needs_human_review: bool = False
    elapsed_ms: int


class OCRBatchRequest(BaseModel):
    images: list[OCRRequest]
    equipment_hint: str | None = None


class OCRBatchResponse(BaseModel):
    request_id: str
    total: int
    processed: int
    results: list[OCRResponse]


class HealthResponse(BaseModel):
    status: str = "ok"
    vllm: str = "unknown"
    redis: str = "unknown"
    paddle: str = "unknown"
    version: str = "0.1.0"