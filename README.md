# OCR Inspeksi Conveyor & Mining Equipment

AI OCR service untuk membaca foto inspeksi harian pada conveyor dan main mining equipment di perusahaan batubara. Didesain throughput ~500 foto/hari, akurasi tinggi sebagai prioritas, diintegrasikan dengan n8n via HTTP webhook.

## Arsitektur

Dual-mode pipeline:

| Mode | Deskripsi | Kebutuhan |
|---|---|---|
| **Demo** (default) | PaddleOCR + regex extraction, tanpa GPU | CPU saja, langsung bisa demo |
| **Production** | Qwen2.5-VL-7B-Instruct fine-tuned LoRA via vLLM | GPU 24GB |

Field output:
- `jenis`, `jalur`, `area`, `lokasi`, `keterangan`, `pengukuran`, `tanggal_jam`

## Quickstart (Demo Mode — Langsung Jalan)

```bash
# Cara 1: Double-click
run_demo.bat

# Cara 2: Manual
pip install -e ".[dev]"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# Buka http://localhost:8000
```

## Demo Online (Publik ke Internet)

### Opsi A: Streamlit (paling mudah, gratis, permanen) ← RECOMMENDED

```bash
# 1. Jalankan lokal dulu
pip install -r requirements.txt
streamlit run streamlit_app.py
# Buka http://localhost:8501

# 2. Deploy ke Streamlit Community Cloud (gratis, permanen):
#    a. Push repo ini ke GitHub
#    b. https://share.streamlit.io → "Create app"
#    c. Pilih repo + file streamlit_app.py
#    d. Selesai! Dapat URL publik https://<nama>.streamlit.app
#    e. Bagikan URL itu sebagai demo online
```

Demo mode memakai **RapidOCR (ONNX-Runtime)** — cross-platform, tanpa GPU,
tanpa PaddlePaddle, jadi jalan mulus di Windows maupun server Linux cloud.

### Opsi B: ngrok (cepat, dari laptop Anda)

1. Download [ngrok](https://ngrok.com/download) → ekstrak `ngrok.exe` ke folder project
2. Jalankan `run_online.bat`
3. Buka http://127.0.0.1:4040 untuk lihat URL publik

### Opsi C: Deploy ke Cloud (Docker)

```bash
# Build & push ke registry Anda
docker build -f Dockerfile.cloud -t ocr-inspeksi .
docker tag ocr-inspeksi registry.anda.com/ocr-inspeksi:latest
docker push registry.anda.com/ocr-inspeksi:latest

# Deploy di:
# - Railway: railway up
# - Render: new Web Service → Docker image
# - HuggingFace Spaces: new Space → Docker
```

## Quickstart (Production Mode — dengan vLLM + GPU)

1. Set `DEMO_MODE=false` di `.env`
2. Pastikan vLLM sudah running dengan model Qwen2.5-VL-7B
3. Jalankan: `docker compose up -d`
4. API tersedia di `http://localhost:8000`

## API Endpoints

| Method | Path | Deskripsi |
|---|---|---|
| `GET` | `/` | Web UI demo page |
| `GET` | `/health` | Health check |
| `POST` | `/ocr` | OCR single (JSON: image_url/image_base64) |
| `POST` | `/ocr/upload` | OCR via file upload (multipart) |
| `POST` | `/ocr/batch` | OCR batch |
| `GET` | `/docs` | Swagger UI |

## Integrasi n8n

Import `n8n/workflow_ocr_inspection.json`. Workflow:

1. Watcher folder / email / WA → trigger tiap 5 menit (batch 20)
2. HTTP Request node → POST `http://fastapi:8000/ocr`
3. Validation node: confidence < 0.75 → human review
4. Postgres/Supabase insert + Power BI dashboard
5. Alert WA/email untuk anomaly

## Hardware

- Demo mode: CPU biasa (2+ core, 8GB RAM)
- Production: 1x GPU 24GB (RTX 3090/4090/A5000) untuk 7B VLM inference