@echo off
echo ============================================
echo  OCR Inspeksi Conveyor &amp; Mining Equipment
echo  Demo Mode (PaddleOCR - tanpa GPU)
echo ============================================
echo.

REM Set demo mode environment variable
set DEMO_MODE=true

REM Check if .env exists, if not copy from example
if not exist .env (
    echo [*] .env not found, copying from .env.example...
    copy .env.example .env
)

echo [*] Installing dependencies...
pip install -e ".[dev]" >nul 2>&1
if errorlevel 1 (
    echo [!] pip install failed. Try: pip install -e ".[dev]"
    exit /b 1
)

echo.
echo [*] Starting OCR server on http://localhost:8000
echo [*] Open browser di http://localhost:8000 untuk demo UI
echo [*] API docs: http://localhost:8000/docs
echo [*] Press Ctrl+C to stop
echo.

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --log-level info

pause