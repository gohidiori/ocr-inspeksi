from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.config import get_settings
from app.logging import configure_logging, get_logger
from app.pipeline.orchestrator import OCRPipeline
from app.schemas import (
    HealthResponse,
    OCRBatchRequest,
    OCRBatchResponse,
    OCRRequest,
    OCRResponse,
)
from app.webui import WEBUI_HTML

configure_logging()
log = get_logger("app.main")

pipeline: OCRPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = OCRPipeline()
    log.info("OCR pipeline started", demo=get_settings().demo_mode)
    yield
    if pipeline:
        await pipeline.close()
    log.info("OCR pipeline shut down")


app = FastAPI(
    title="OCR Inspeksi Conveyor & Mining Equipment",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    vllm_status = "ok" if not get_settings().demo_mode else "demo_mode"
    return HealthResponse(
        vllm=vllm_status,
        redis="disabled",
        paddle="enabled" if get_settings().fallback_enabled else "disabled",
    )


@app.post("/ocr", response_model=OCRResponse, tags=["ocr"])
async def ocr_single(req: OCRRequest) -> OCRResponse:
    if pipeline is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "pipeline belum siap")
    if not req.image_url and not req.image_base64:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "image_url atau image_base64 wajib diisi")
    return await pipeline.run(req)


@app.post("/ocr/upload", response_model=OCRResponse, tags=["ocr"])
async def ocr_upload(file: UploadFile = File(...), hint: str = Form("")) -> OCRResponse:
    if pipeline is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "pipeline belum siap")
    import base64

    contents = await file.read()
    if not contents:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "file kosong")
    b64 = base64.b64encode(contents).decode()
    req = OCRRequest(image_base64=b64, equipment_hint=hint or None)
    return await pipeline.run(req)


@app.post("/ocr/batch", response_model=OCRBatchResponse, tags=["ocr"])
async def ocr_batch(req: OCRBatchRequest) -> OCRBatchResponse:
    if pipeline is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "pipeline belum siap")
    if not req.images:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "images tidak boleh kosong")
    results = await pipeline.run_batch(req.images, req.equipment_hint)
    from uuid import uuid4

    return OCRBatchResponse(
        request_id=str(uuid4()),
        total=len(req.images),
        processed=len(results),
        results=results,
    )


@app.get("/", response_class=HTMLResponse, tags=["ui"])
async def demo_page():
    return HTMLResponse(WEBUI_HTML)


@app.get("/ui", response_class=HTMLResponse, tags=["ui"])
async def ui_page():
    return HTMLResponse(WEBUI_HTML)