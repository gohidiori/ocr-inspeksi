@echo off
setlocal enabledelayedexpansion
title OCR Inspeksi - Online Demo via ngrok

echo ============================================
echo  OCR Inspeksi - Online Demo Setup
echo ============================================
echo.

py -3 --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] Python tidak ditemukan. Install Python 3.10+ dulu.
    pause & exit /b 1
)

if not exist "ngrok.exe" (
    echo [*] ngrok.exe tidak ditemukan di folder ini.
    echo [*] Download ngrok sekali saja (free, tidak perlu login untuk tunnel):
    echo.
    echo     https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-windows-amd64.zip
    echo.
    echo [*] Ekstrak ngrok.exe ke folder ini, lalu jalankan ulang script.
    start "" "https://ngrok.com/download"
    pause & exit /b 1
)

echo [*] Ngrok found. Starting services...
echo.

start "OCR-Server" /min cmd /c "set DEMO_MODE=true && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

echo [*] Waiting for server... (5s)
timeout /t 5 /nobreak >nul

echo [*] Creating ngrok tunnel...
start "Ngrok-Tunnel" cmd /c "ngrok.exe http 8000"

echo.
echo ============================================
echo   SERVER + TUNNEL AKTIF
echo.
echo   Cek URL publik di:  http://127.0.0.1:4040
echo   (Ngrok dashboard menampilkan URL yang bisa dishare)
echo.
echo   Atau cek via terminal:
echo     curl -s http://127.0.0.1:4040/api/tunnels
echo.
echo   Tutup window ini untuk stop semua service.
echo ============================================
pause >nul

echo Stopping services...
taskkill /FI "WINDOWTITLE eq OCR-Server*" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Ngrok-Tunnel*" /F >nul 2>&1