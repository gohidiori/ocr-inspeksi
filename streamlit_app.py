"""
Streamlit Demo - OCR Inspeksi Conveyor & Mining Equipment

Menjalankan pipeline OCR (preprocess + PaddleOCR/regex + postprocess) dengan UI interaktif.

Run:
    streamlit run streamlit_app.py

Deploy ke Streamlit Cloud:
    1. Push repo ke GitHub
    2. https://share.streamlit.io → New app → pilih repo + streamlit_app.py
    3. Otomatis online dengan URL publik https://<app>.streamlit.app
"""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

# Pastikan path root project masuk sys.path (untuk cloud/standalone)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pipeline import postprocess, preprocess  # noqa: E402
from app.pipeline.demo_ocr import DemoOCR  # noqa: E402

st.set_page_config(
    page_title="OCR Inspeksi Conveyor & Mining Equipment",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

EQUIPMENT_HINTS = ["", "conveyor", "crusher", "hauler", "excavator", "belt", "screening"]

FIELD_LABELS = {
    "jenis": "Jenis",
    "jalur": "Jalur",
    "area": "Area",
    "lokasi": "Lokasi",
    "keterangan": "Keterangan",
    "pengukuran": "Pengukuran",
    "tanggal_jam": "Tanggal & Jam",
}


@st.cache_resource(show_spinner=False)
def get_demo_ocr() -> DemoOCR:
    return DemoOCR()


@st.cache_resource(show_spinner=False)
def _load_pipeline_state():
    """Cache flag: apakah PaddleOCR tersedia di environment ini."""
    return True


def run_ocr(img: Image.Image, equipment_hint: str | None = None) -> dict:
    cleaned, meta = preprocess.preprocess(img)
    ocr = get_demo_ocr()
    raw, model_conf = ocr.extract(cleaned, equipment_hint)
    normalized, warnings = postprocess.normalize_fields(
        raw,
        exif_timestamp=meta.get("exif_timestamp"),
        exif_priority=True,
    )
    pengukuran = normalized.get("pengukuran") or {}
    normalized["pengukuran"] = pengukuran if isinstance(pengukuran, dict) else {"raw": pengukuran}
    confidence = postprocess.estimate_confidence(normalized, warnings, model_conf)
    normalized["confidence"] = confidence
    normalized["warnings"] = warnings
    normalized["elapsed_ms"] = int(meta.get("elapsed_ms", 0))
    return normalized


def style_css() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #0f1923; }
        [data-testid="stSidebar"] { background: #182230; border-right: 1px solid #263040; }
        h1, h2, h3 { color: #00c2a4 !important; }
        .block-container { padding-top: 1.5rem; }
        .stButton>button {
            background: #00c2a4; color: #000; font-weight: 600; border: none;
            border-radius: 8px; padding: 0.55rem 1.2rem; width: 100%;
        }
        .stButton>button:hover { opacity: 0.85; color: #000; }
        div[data-testid="stFileUploaderDropzone"] {
            background: #182230; border: 2px dashed #263040; border-radius: 10px;
        }
        .badge-ok {
            display: inline-block; padding: 4px 14px; border-radius: 20px;
            background: rgba(0,194,164,.15); color: #00c2a4; font-weight: 600; font-size: .85rem;
        }
        .badge-review {
            display: inline-block; padding: 4px 14px; border-radius: 20px;
            background: rgba(240,160,0,.15); color: #f0a000; font-weight: 600; font-size: .85rem;
        }
        .field-card {
            background: #182230; border: 1px solid #263040; border-radius: 10px;
            padding: 14px 18px; margin-bottom: 10px;
        }
        .field-label { color: #8899aa; font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
        .field-value { color: #e0e8f0; font-size: 1rem; margin-top: 4px; word-break: break-word; }
        .warn-box {
            background: rgba(240,160,0,.08); border: 1px solid rgba(240,160,0,.25);
            border-radius: 8px; padding: 10px 14px; color: #f0a000; font-size: .82rem; margin-top: 8px;
        }
        .meta-text { color: #667788; font-size: .78rem; margin-top: 12px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_result(result: dict) -> None:
    confidence = result.get("confidence", 0.0)
    warnings = result.get("warnings", [])
    needs_review = confidence < 0.75

    col_badge, col_meta = st.columns([1, 2])
    with col_badge:
        if needs_review:
            st.markdown(f'<span class="badge-review">⚠️ Perlu Review Manual — {confidence:.0%}</span>', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="badge-ok">✓ OK — Confidence {confidence:.0%}</span>', unsafe_allow_html=True)
    with col_meta:
        elapsed = result.get("elapsed_ms", 0)
        st.markdown(f'<div class="meta-text">Waktu proses: {elapsed / 1000:.1f}s</div>', unsafe_allow_html=True)

    for key, label in FIELD_LABELS.items():
        if key == "pengukuran":
            value = result.get("pengukuran") or {}
            if isinstance(value, dict):
                value = value.get("raw", value) if "raw" in value else value
            text = ", ".join(f"{k}: {v}" for k, v in value.items()) if value else "-"
        else:
            value = result.get(key)
            text = str(value) if value else "-"
        st.markdown(
            f'<div class="field-card"><div class="field-label">{label}</div>'
            f'<div class="field-value">{text}</div></div>',
            unsafe_allow_html=True,
        )

    if warnings:
        st.markdown(
            '<div class="warn-box"><b>Warnings:</b><br>' + "<br>".join(warnings) + "</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    style_css()

    st.title("🔍 OCR Inspeksi Conveyor & Mining Equipment")
    st.caption("Upload foto inspeksi → ekstraksi otomatis 7 field: Jenis, Jalur, Area, Lokasi, Keterangan, Pengukuran, Tanggal & Jam.")

    with st.sidebar:
        st.header("⚙️ Konfigurasi")
        equipment_hint = st.selectbox(
            "Tipe Equipment (optional)",
            options=EQUIPMENT_HINTS,
            index=0,
            format_func=lambda x: {"": "— Tidak tahu / tidak perlu —"}.get(x, x.title()),
        )
        st.caption("Hint membantu model memahami konteks foto (conveyor, crusher, dll).")

        st.divider()
        st.subheader("Cara Demo")
        st.markdown(
            """
            1. Upload foto inspeksi (JPG/PNG)
            2. Pilih tipe equipment (optional)
            3. Klik **Proses OCR**
            4. Lihat hasil 7 field di kanan
            """
        )
        st.divider()
        st.caption("v0.1.0 · Qwen2.5-VL-ready · demo mode (RapidOCR)")

    left, right = st.columns([1, 1], gap="large")

    # Sample image untuk demo cepat (path relatif, aman di cloud)
    SAMPLE_PATH = Path(__file__).resolve().parent / "sample_data" / "sample_inspection.jpg"
    if SAMPLE_PATH.exists():
        with st.sidebar:
            st.divider()
            if st.button("📥 Gunakan Sample Foto", use_container_width=True):
                st.session_state["use_sample"] = True
                st.session_state["sample_bytes"] = SAMPLE_PATH.read_bytes()
                st.rerun()

    def _active_image() -> tuple[Image.Image, str] | None:
        if st.session_state.get("use_sample") and not uploaded:
            return Image.open(io.BytesIO(st.session_state["sample_bytes"])), "sample_inspection.jpg"
        if uploaded is not None:
            return Image.open(io.BytesIO(uploaded.getvalue())), uploaded.name
        return None

    with left:
        st.subheader("📷 Foto Inspeksi")
        uploaded = st.file_uploader("Upload foto inspeksi", type=["jpg", "jpeg", "png", "webp", "heic"])
        process_clicked = st.button("🚀 Proses OCR", use_container_width=True, type="primary")

        active = _active_image()
        if active is not None:
            img, name = active
            st.image(img, caption=name, use_container_width=True)
        else:
            st.info("👈 Upload foto, atau klik **Gunakan Sample Foto** di sidebar.")

    with right:
        st.subheader("📋 Hasil OCR")
        active = _active_image()
        if active is None:
            return

        img, name = active
        if process_clicked:
            try:
                import time

                t0 = time.perf_counter()
                with st.spinner("Memproses OCR..."):
                    result = run_ocr(img, equipment_hint or None)
                    result["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
                render_result(result)
            except Exception as e:
                st.error(f"Gagal memproses: {e}")
        else:
            st.info("Klik **Proses OCR** untuk mengekstrak data dari foto.")


if __name__ == "__main__":
    main()
