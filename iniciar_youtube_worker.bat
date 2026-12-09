@echo off
title TKD Stream HUD - Worker YouTube (Local -> Vercel)
echo =====================================================================
echo   TKD STREAM HUD | Worker de YouTube / YouTube Live (720p + Daedo/WT)
echo   Conectando a: https://tkd-event-broker.onrender.com/api/eventos
echo =====================================================================
echo.
echo Deja esta ventana abierta y pega cualquier enlace de YouTube en:
echo   https://tkd-stream-poc.vercel.app
echo.
cd /d "%~dp0vision-worker"
venv\Scripts\python.exe detector.py --endpoint https://tkd-event-broker.onrender.com/api/eventos --skip 2
pause
