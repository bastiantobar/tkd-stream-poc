@echo off
chcp 65001 >nul
title TKD Stream HUD - Worker YouTube (Local a Vercel)
echo =====================================================================
echo   TKD STREAM HUD - Worker de YouTube / YouTube Live (720p + Daedo/WT)
echo   Conectando a: https://tkd-event-broker.onrender.com/api/eventos
echo =====================================================================
echo.
echo Deja esta ventana abierta y pega cualquier enlace de YouTube en:
echo   https://tkd-stream-poc.vercel.app
echo.

cd /d "%~dp0..\vision-worker"
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] No se encontro venv\Scripts\python.exe en %CD%
    pause
    exit /b 1
)

venv\Scripts\python.exe detector.py --endpoint https://tkd-event-broker.onrender.com/api/eventos --skip 2
echo.
echo [INFO] El worker termino con codigo %ERRORLEVEL%.
pause
